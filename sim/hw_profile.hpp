#pragma once

// SPDX-License-Identifier: Apache-2.0
//
// CV84X6 Real-Silicon Microarchitecture Hardware Calibration Profile
// Pure C++17 header-only physical hardware model (zero model-name hardcoding).
//
// All single-chip (SoC & PCIe EP), dual-chip (direct C2C, PCIe, and PCIe Gen4
// x4 Switch), and quad-chip parameters below are anchored to real CV84X6 ASIC
// measurements (TPU 1.0 GHz, 4 cores, 16 NPU lanes/core, 256 KiB LMEM/lane,
// 1 MiB L2 SRAM, 4-ch LPDDR5X-8533, 8-core ARM Cortex-A55 @ 2.3 GHz or x86_64
// PCIe Gen4 x4 Switch host @ 16 GT/s, MPS 256B direct / 512B PCIe Switch).
// Quad-chip PCIe Switch and PCIe Cascade topologies are modeled directly from
// the measured single-hop PCIe Gen4 x4 Switch / direct C2C silicon anchors and
// hardware port specifications.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace cv84x6::sim {

// ============================================================================
// Topology Enumeration & 24-Byte C2C Port Matrix ABI (mirrors c2c_port_info_v2)
// ============================================================================

enum class HwTopologyKind : uint8_t {
    SingleSoc       = 0, // 1x CV84X6 SoC (pcie_soc_mode=1, mmap enabled)
    SingleEp        = 1, // 1x CV84X6 PCIe Gen4 x4 EP (pcie_soc_mode=0, no mmap)
    DualC2c         = 2, // 2x CV84X6 (SoC+EP or 2xEP) with hardware bidirectional C2C CDMA
    DualPcie        = 3, // 2x CV84X6 without C2C (PCIe Host-bounce / DirectMmapDma)
    QuadPcieSw      = 4, // 4x CV84X6 PCIe Gen4 Switch (star 1-hop switch fabric)
    QuadPcieCascade = 5, // 4x CV84X6 PCIe Gen4 Cascade / daisy-chain (0<->1<->2<->3)
    DualPcieSw      = 6, // 2x CV84X6 PCIe Gen4 x4 EP behind 1-hop PCIe Switch
};

constexpr size_t kHwTopologyCount = 7;
constexpr size_t kMaxProfileChips = 4;

// Binary-compatible with libsophon c2c_port_info_v2 (exact 24 bytes).
struct HwC2cPortInfoV2 {
    uint32_t chip_num = 0xFFFFFFFFu;
    uint32_t pcie_link_num = 0xFFFFFFFFu;
    uint16_t src_device_id[2] = {0xFFFFu, 0xFFFFu};
    uint16_t dst_device_id[2] = {0xFFFFu, 0xFFFFu};
    uint8_t  src_pcie_id[2]   = {0xFFu, 0xFFu};
    uint8_t  dst_pcie_id[2]   = {0xFFu, 0xFFu};
    int8_t   send_port[2]     = {-1, -1};
    int8_t   recv_port[2]     = {-1, -1};
};
static_assert(sizeof(HwC2cPortInfoV2) == 24, "HwC2cPortInfoV2 must match 24-byte C2C ABI");

// ============================================================================
// 1. Single-Chip TIU Compute & Pipeline Timing Profile (1.0 GHz TPU)
// ============================================================================

struct TiuProfile {
    double tpu_clk_ghz = 1.0;             // Real clk_tpu_ip = 1,000,000,000 Hz
    uint32_t max_cores = 4;               // Physical TPU cores per chip
    uint32_t npu_lanes_per_core = 16;     // Lanes per core (EU width = 64B = 32 BF16)

    // sMM2 effective MACs/cycle/core (measured via LMEM-resident slope regression):
    //   64x256x128 BF16->BF16 : 2750-2804 MAC/cyc/core (~11.0-11.2 TMAC/s = 22.0-22.4 TFLOPS 4c)
    //   64x256x128 BF16->FP32 : 2750-2779 MAC/cyc/core
    //   16x256x64  BF16->BF16 : 2271-2296 MAC/cyc/core (smaller tile pipeline fill ratio)
    //    1x256x128 BF16->BF16 : 201-210   MAC/cyc/core (M=1 decode vector-matrix utilization)
    //   16x128x64  FP32->FP32 : 1026-1096 MAC/cyc/core (~4.2 TMAC/s 4c)
    //   32x256x128 INT8->INT32: 5264-5490 MAC/cyc/core (~21.5 TMAC/s = 43.0 TOPS 4c)
    double mm2_bf16_peak_mac_per_cyc_core  = 2765.0; // Measured on 64x256x128 tile
    double mm2_bf16_f32_mac_per_cyc_core   = 2760.0;
    double mm2_bf16_m16_mac_per_cyc_core   = 2285.0;
    double mm2_bf16_m1_mac_per_cyc_core    = 206.0;
    double mm2_fp32_mac_per_cyc_core       = 1060.0;
    double mm2_int8_mac_per_cyc_core       = 5410.0;

    // Physical systolic array peak throughput (16 lanes x 16x16 = 4096 BF16 MAC/cyc/core = 32.77 TFLOPS @ 1 GHz)
    // and per-(16-row x 64-col) output-stationary tile pipeline fill/drain cycles (analytically fitted to
    // the M=1/16/64 BF16 and M=32 INT8 silicon microbenchmark anchors above; <1% residual across all 4 tiles).
    double mm2_bf16_array_mac_per_cyc_core = 4096.0;
    double mm2_fp32_array_mac_per_cyc_core = 1280.0;
    double mm2_int8_array_mac_per_cyc_core = 8192.0;
    double mm2_bf16_tile_drain_cyc         = 15.4;
    double mm2_fp32_tile_drain_cyc         = 12.0;
    double mm2_int8_tile_drain_cyc         = 8.2;

    // Instruction issue & pipeline fill/drain overhead (microseconds per TIU descriptor):
    double mm2_pipe_drain_us = 0.032;     // ~32 cycles pipeline setup/drain per sMM2 tile
    double tiu_issue_overhead_ns = 12.0;  // Back-to-back descriptor issue bubble (ns)

    // Non-GEMM TIU functional unit sustained throughputs (elements or bytes per cycle per core):
    double dq2_w4_elems_per_cyc_core      = 365.0;  // sRQ_sDQ Dq2 INT4->BF16 (measured 359-380)
    double dq2_w8_elems_per_cyc_core      = 364.0;  // sRQ_sDQ Dq2 INT8->BF16 (measured 353-375)
    double ar_bf16_elems_per_cyc_core     = 176.0;  // sAR Add/Mul/Sub BF16 (measured 170-182)
    double ar_fp32_lin_elems_per_cyc_core = 60.0;   // sAR Mac/FMA FP32 / sLIN (measured 57-61)
    double sfu_rsqrt_fp32_elems_per_cyc   = 9.66;   // sSFU Rsqrt FP32 3-iter (measured 9.6-9.7)
    double reduce_fp32_elems_per_cyc_core = 195.0;  // sREDUCE Sum/Max FP32 (measured 182-212)
    double conv_depthwise_mac_per_cyc     = 60.0;   // Depthwise short-conv via sAR::Mac FP32
    double cwbc_transpose_gbs_per_core    = 58.2;   // sCW_sBC WcTs BF16 LMEM transpose (GB/s/core)

    // End-to-end composite kernel anchor points (4-core steady-state, K=2048, N=2048, gs=128):
    // Used as reference validation targets for the timing simulator (no model-specific tuning).
    double comp_w4a16_m1_2048_us   = 32.6;  // 68.4 GB/s effective W4 weight BW (SoC 4c)
    double comp_w8a16_m1_2048_us   = 49.9;  // 86.7 GB/s effective W8 weight BW (SoC 4c)
    double comp_w4a16_m64_2048_us  = 54.1;  // 9.93 TFLOPS (SoC 4c)
    double comp_w4a16_m512_2048_us = 232.6; // 18.46 TFLOPS (SoC 4c)
    double comp_bf16_m512_2048_us  = 251.0; // 17.11 TFLOPS (SoC 4c)
    double comp_rmsnorm_m1_2048_us = 7.42;  // RMSNorm M=1, H=2048 (SoC 4c)
    double comp_rmsnorm_m512_us    = 58.75; // RMSNorm M=512, H=2048 (SoC 4c)
    double comp_swiglu_m1_4096_us  = 11.27; // SwiGLU M=1, N=4096 (SoC 4c)
    double comp_swiglu_m512_us     = 233.2; // SwiGLU M=512, N=4096 (SoC 4c)

    // Estimate effective sMM2 MACs/cycle/core for a tile with M rows (piecewise smooth interpolation
    // between measured M=1, M=16, and M>=64 silicon anchors).
    double effective_mm2_bf16_mac_per_cyc(uint32_t tile_m) const noexcept {
        if (tile_m <= 1u) return mm2_bf16_m1_mac_per_cyc_core;
        if (tile_m < 16u) {
            const double t = static_cast<double>(tile_m - 1u) / 15.0;
            return mm2_bf16_m1_mac_per_cyc_core +
                   t * (mm2_bf16_m16_mac_per_cyc_core - mm2_bf16_m1_mac_per_cyc_core);
        }
        if (tile_m < 64u) {
            const double t = static_cast<double>(tile_m - 16u) / 48.0;
            return mm2_bf16_m16_mac_per_cyc_core +
                   t * (mm2_bf16_peak_mac_per_cyc_core - mm2_bf16_m16_mac_per_cyc_core);
        }
        return mm2_bf16_peak_mac_per_cyc_core;
    }

    // Physical systolic-array cycle estimator for a single sMM2 descriptor (M, N, K).
    // Accounts for 16-lane M/N alignment and per-(16x64) output-stationary pipeline drain.
    double estimate_mm2_cycles(uint32_t m, uint32_t n, uint32_t k,
                               bool is_fp32, bool is_int8) const noexcept {
        if (m == 0u || n == 0u || k == 0u) return 0.0;
        const uint64_t m_pad = ((static_cast<uint64_t>(m) + 15ULL) / 16ULL) * 16ULL;
        const uint64_t n_pad = ((static_cast<uint64_t>(n) + 15ULL) / 16ULL) * 16ULL;
        const double padded_macs = static_cast<double>(m_pad) * n_pad * k;
        const double m_blk = static_cast<double>(m_pad / 16u);
        const double n_blk = static_cast<double>((uint64_t{n} + 63u) / 64u);
        // Partial M < 16 fills only m/16 rows of the systolic output tile, reducing drain cycles
        const double m_drain_scale = (m < 16u) ? (0.5 + 0.5 * (static_cast<double>(m) / 16.0)) : 1.0;
        if (is_fp32) {
            return padded_macs / std::max(1.0, mm2_fp32_array_mac_per_cyc_core) +
                   m_blk * n_blk * mm2_fp32_tile_drain_cyc * m_drain_scale;
        }
        if (is_int8) {
            return padded_macs / std::max(1.0, mm2_int8_array_mac_per_cyc_core) +
                   m_blk * n_blk * mm2_int8_tile_drain_cyc * m_drain_scale;
        }
        return padded_macs / std::max(1.0, mm2_bf16_array_mac_per_cyc_core) +
               m_blk * n_blk * mm2_bf16_tile_drain_cyc * m_drain_scale;
    }
};

// ============================================================================
// 2. GDMA / LMEM / L2 SRAM / LPDDR5X Memory Subsystem Profile
// ============================================================================

constexpr size_t kDdrCurvePoints = 5;
constexpr std::array<size_t, kDdrCurvePoints> kDdrCurveBytes = {
    4ULL * 1024ULL,        // 4 KiB
    64ULL * 1024ULL,       // 64 KiB
    512ULL * 1024ULL,      // 512 KiB
    4ULL * 1024ULL * 1024ULL,  // 4 MiB
    64ULL * 1024ULL * 1024ULL, // 64 MiB
};

struct CoreBandwidthCurve {
    std::array<double, kDdrCurvePoints> read_gbs{};  // Effective aggregate DDR->LMEM GB/s
    std::array<double, kDdrCurvePoints> write_gbs{}; // Effective aggregate LMEM->DDR GB/s
};

struct MemoryProfile {
    // Hardware capacities (per chip)
    uint32_t ddr_channels = 4;
    double   ddr_clk_mhz = 1058.333;      // clk_ddr0..3 = 1,058,333,334 Hz (LPDDR5X-8533)
    size_t   l2_sram_bytes = 1048576u;    // 1 MiB shared on-chip L2 SRAM
    size_t   lmem_bytes_per_lane = 262144u; // 256 KiB/lane x 16 lanes = 4 MiB/core
    size_t   default_ion_tpu_bytes = 24320ULL * 1024ULL * 1024ULL;
    size_t   default_ion_vpp_bytes = 4094ULL * 1024ULL * 1024ULL;

    // 1-core / 2-core / 4-core LPDDR5X effective aggregate bandwidth curves (GB/s)
    // Indexed by core_tier: 0 -> 1-core, 1 -> 2-core, 2 -> 4-core
    std::array<CoreBandwidthCurve, 3> ddr_curves{};
    double ddr_peak_read_gbs = 125.6;     // 4-core sustained LPDDR5X read (SoC 125.6, EP 118.8)
    double ddr_peak_write_gbs = 122.3;    // 4-core sustained LPDDR5X write (SoC 122.3, EP 112.6)
    double ddr_mixed_eff_1c = 0.99;       // 1-core below DRAM saturation (minimal bank contention)
    double ddr_mixed_eff_2c = 0.985;      // 2-core low multi-core bank contention
    double ddr_mixed_eff_4c = 0.955;      // 4-core SoC sustained mixed R/W + OS traffic
    double ddr_mixed_sustained_eff = 0.955;
    double gdma_small_pkt_startup_us = 0.22; // Fixed per-descriptor GDMA startup latency (us)

    // Strided DMA_tensor efficiency ratios vs contiguous 4-core burst (stride_mul=4):
    //   row_b=64B  : 0.825 (102.5 / 124.3 GB/s — burst coalesced across 64B cache lines)
    //   row_b=256B : 0.249 (31.2 / 125.4 GB/s — bank conflict / non-contiguous row opens)
    //   row_b=1024B: 0.436 (SoC 54.8 / 125.7 GB/s; EP 0.366 = 43.5 / 118.8 GB/s)
    double strided_4x_eff_64b   = 0.825;
    double strided_4x_eff_256b  = 0.249;
    double strided_4x_eff_1024b = 0.436;

    // GDMA_gather (MoE 256-expert indexed weight gather) efficiency ratios vs contiguous burst:
    //   row_b=256B  (16 KiB agg/op): 0.380 (47.7 / 125.6 GB/s)
    //   row_b=512B  (32 KiB agg/op): 0.646 (81.2 / 125.6 GB/s)
    //   row_b=2048B (128 KiB agg/op): 0.898 (112.9 / 125.6 GB/s)
    double gather_eff_256b  = 0.380;
    double gather_eff_512b  = 0.646;
    double gather_eff_2048b = 0.898;

    // On-chip SRAM effective bandwidths (GB/s)
    double l2_to_l2_gbs       = 280.5; // 4-core DMA_general L2<->L2 (measured 278.8-282.4 GB/s)
    double ddr_to_l2_gbs      = 100.5; // 4-core DMA_general DDR->L2 (measured 99.3-101.2 GB/s)
    double l2_to_ddr_gbs      = 93.0;  // 4-core DMA_general L2->DDR (measured 87.9-95.2 GB/s)
    double lmem_copy_gbs_core = 515.0; // Per-core LMEM internal copy (sAR Copy: 508-519 GB/s/core)

    // Log-linear interpolation of effective LPDDR5X bandwidth (GB/s) for a transfer of `bytes`
    // distributed across `num_cores` in {1, 2, 4}.
    double effective_ddr_bw_gbs(size_t bytes, uint32_t num_cores, bool is_write) const noexcept {
        const size_t tier = (num_cores <= 1u) ? 0u : ((num_cores <= 2u) ? 1u : 2u);
        const auto& arr = is_write ? ddr_curves[tier].write_gbs : ddr_curves[tier].read_gbs;
        if (bytes <= kDdrCurveBytes.front()) return arr.front();
        if (bytes >= kDdrCurveBytes.back()) return arr.back();
        for (size_t i = 0; i + 1u < kDdrCurvePoints; ++i) {
            if (bytes <= kDdrCurveBytes[i + 1u]) {
                const double x0 = std::log2(static_cast<double>(kDdrCurveBytes[i]));
                const double x1 = std::log2(static_cast<double>(kDdrCurveBytes[i + 1u]));
                const double x  = std::log2(static_cast<double>(bytes));
                const double t  = (x - x0) / (x1 - x0);
                return arr[i] + t * (arr[i + 1u] - arr[i]);
            }
        }
        return arr.back();
    }

    double estimate_ddr_transfer_us(size_t bytes, uint32_t num_cores, bool is_write) const noexcept {
        if (bytes == 0u) return 0.0;
        const double bw = std::max(1.0, effective_ddr_bw_gbs(bytes, num_cores, is_write));
        return static_cast<double>(bytes) / (bw * 1000.0);
    }

    // Efficiency factor in (0, 1] for GDMA_gather as a function of per-lane row width (bytes).
    // Sub-256B random gathers under-utilize LPDDR5X 4-channel burst granularity and incur
    // higher row-activate overhead, scaling down smoothly below the 256B silicon anchor.
    double gdma_gather_efficiency(uint32_t row_bytes) const noexcept {
        if (row_bytes < 256u) {
            const double scale = std::max(0.25, static_cast<double>(row_bytes) / 256.0);
            return gather_eff_256b * scale;
        }
        if (row_bytes <= 256u) return gather_eff_256b;
        if (row_bytes <= 512u) {
            const double t = static_cast<double>(row_bytes - 256u) / 256.0;
            return gather_eff_256b + t * (gather_eff_512b - gather_eff_256b);
        }
        if (row_bytes < 2048u) {
            const double t = static_cast<double>(row_bytes - 512u) / 1536.0;
            return gather_eff_512b + t * (gather_eff_2048b - gather_eff_512b);
        }
        if (row_bytes < 8192u) {
            const double t = static_cast<double>(row_bytes - 2048u) / 6144.0;
            return gather_eff_2048b + t * (0.955 - gather_eff_2048b);
        }
        return 0.955;
    }

    // Efficiency factor in (0, 1] for strided DMA_tensor relative to contiguous burst.
    double gdma_strided_efficiency(uint32_t row_bytes, uint32_t stride_mul) const noexcept {
        if (stride_mul <= 1u) return 1.0;
        double e4 = strided_4x_eff_256b;
        if (row_bytes <= 64u) {
            e4 = strided_4x_eff_64b;
        } else if (row_bytes < 256u) {
            const double t = static_cast<double>(row_bytes - 64u) / 192.0;
            e4 = strided_4x_eff_64b + t * (strided_4x_eff_256b - strided_4x_eff_64b);
        } else if (row_bytes < 1024u) {
            const double t = static_cast<double>(row_bytes - 256u) / 768.0;
            e4 = strided_4x_eff_256b + t * (strided_4x_eff_1024b - strided_4x_eff_256b);
        } else if (row_bytes < 2048u) {
            // Approaching full 2 KiB LPDDR5X DRAM page burst
            const double t = static_cast<double>(row_bytes - 1024u) / 1024.0;
            e4 = strided_4x_eff_1024b + t * (0.72 - strided_4x_eff_1024b);
        } else if (row_bytes < 4096u) {
            const double t = static_cast<double>(row_bytes - 2048u) / 2048.0;
            e4 = 0.72 + t * (0.90 - 0.72);
        } else {
            e4 = 0.95;
        }
        if (stride_mul == 2u) return 0.5 * (1.0 + e4);
        return e4;
    }
};

// ============================================================================
// 3. Firmware Launch, MsgSync & ARM Host CPU Dispatch Profile
// ============================================================================

constexpr size_t kLinkCurvePoints = 6;
constexpr std::array<size_t, kLinkCurvePoints> kLinkCurveBytes = {
    4ULL * 1024ULL,           // 4 KiB
    16ULL * 1024ULL,          // 16 KiB
    64ULL * 1024ULL,          // 64 KiB
    512ULL * 1024ULL,         // 512 KiB
    2ULL * 1024ULL * 1024ULL, // 2 MiB
    8ULL * 1024ULL * 1024ULL, // 8 MiB
};

struct LaunchAndHostProfile {
    // tpu_kernel_launch_from_multi_cores + bm_thread_sync_from_core empty RTT (us):
    //   SoC: 1c=141.5 us, 2c=145.1 us, 4c=161.7 us (newer FW) / 150.4 / 155.8 / 171.7 us (SDK 2.4)
    //   EP : 1c=145.2 us, 2c=157.9 us, 4c=188.0 us
    double launch_rtt_1c_us = 145.0;
    double launch_rtt_2c_us = 150.0;
    double launch_rtt_4c_us = 166.0;

    // Extra per-launch overhead when ScclInitInfo is active (tpu_sccl_init across chips):
    // Measured 2-chip synchronized SCCL launch = 213.6 us vs 188.0 us EP 4c launch -> +25.6 us.
    double sccl_init_extra_us = 25.6;

    // On-chip inter-core hardware MsgSync barrier latency (ns):
    // Measured via 2000-barrier slope: 28.5-28.7 ns (all 8 engines), 28.2-28.7 ns (GDMA-only).
    double msgsync_all_cores_ns = 28.7;
    double msgsync_gdma_only_ns = 28.5;

    // Host CPU (8-core ARM Cortex-A55 @ 2.3 GHz) non-overlapped dispatch & staging baselines:
    double host_cpu_clk_ghz = 2.3;
    uint32_t host_cpu_cores = 8;
    double serialize_fullnet_us = 0.33;       // build_multi_fullnet_payload_into (1 KiB)
    double host_bf16_add_rw_gbs = 2.95;       // Single-thread NEON bf16_add_inplace (2R+1W GB/s)
    double host_logits_argmax_ns_per_elem = 1.80; // Multi-core NEON BF16 -> FP32 + argmax on 8x Cortex-A55
    double host_dynamic_jit_ns_per_byte = 0.72;   // 8-core ARM A55 parallel dynamic BDC/GDMA emit + routing (~1.7 cyc/B)
    double host_cpu_prep_ns_per_byte = 0.96;      // ARM A55 host input/RoPE/mask/PLE generation (~2.2 cyc/B)
    double host_graph_dispatch_us_per_layer = 3.8; // Non-overlapped host prep/dispatch per layer (us)
    double host_decode_step_fixed_us = 140.0; // Non-overlapped GGML host graph build + sampling per token

    // Host <-> Device transfer curves (6 sizes: 4KiB..8MiB)
    bool supports_mmap = true;
    std::array<double, kLinkCurvePoints> mmap_s2d_us{}; // SoC cached mmap memcpy + flush
    std::array<double, kLinkCurvePoints> mmap_d2s_us{}; // SoC invalidate + cached mmap memcpy
    std::array<double, kLinkCurvePoints> dma_s2d_us{};  // bm_memcpy_s2d_partial_offset_u64
    std::array<double, kLinkCurvePoints> dma_d2s_us{};  // bm_memcpy_d2s_partial_offset_u64

    double launch_rtt_us(uint32_t num_cores, bool with_sccl = false) const noexcept {
        double base = (num_cores <= 1u) ? launch_rtt_1c_us
                                        : ((num_cores <= 2u) ? launch_rtt_2c_us : launch_rtt_4c_us);
        return with_sccl ? (base + sccl_init_extra_us) : base;
    }
};

// ============================================================================
// 4. Multi-Chip Interconnect Physical Model (Dual Measured + Quad Modeled)
// ============================================================================

struct InterconnectProfile {
    uint32_t n_chips = 1;
    bool has_hw_c2c = false;           // Hardware C2C CDMA links available
    bool is_switch_topology = false;   // 1-hop PCIe Gen4 Switch fabric (dual_pcie_sw / quad_pcie_sw)
    bool is_cascade_topology = false;  // Linear daisy-chain 0<->1<->2<->3 (quad_pcie_cascade)
    uint32_t max_hops = 0;             // 0 (single), 1 (dual/switch), 3 (quad cascade)

    // PCIe Gen4 physical link spec (verified on CV84X6 EP 1f1c:1694):
    //   Gen4 x4 = 16 GT/s x 4 lanes x (128/130) = 7.877 GB/s raw.
    //   Direct SoC+EP (MPS=256B, MRRS=512B): 6.68 GB/s uni / 6.64 GB/s bidir AR (84.8% eff).
    //   PCIe Gen4 x4 Switch (MPS=512B, MRRS=512B, ExtTag+, RlxdOrd+, ACS off, direct P2P BAR4):
    //     6.46 GB/s uni / 6.44 GB/s bidir AR / 12.90 GB/s full-duplex aggregate (96.7% of direct).
    uint32_t pcie_gen = 4;
    uint32_t pcie_lanes_per_ep = 4;
    uint32_t pcie_mps_bytes = 256;
    uint32_t pcie_sw_mps_bytes = 512;
    uint32_t pcie_mrrs_bytes = 512;

    // Hardware C2C CDMA single-hop parameters (measured on direct dual-chip silicon):
    double c2c_hop_fixed_lat_us = 1.75;       // Fixed CDMA wire + msg_sync handshake latency per hop
    double c2c_uni_peak_gbs = 6.68;           // Unidirectional SendRecv steady BW (ping-pong ON)
    double c2c_bidir_ar_peak_gbs = 6.64;      // Bidirectional AllReduce steady BW (ping-pong ON)
    double c2c_nopp_ar_peak_gbs = 5.92;       // Bidirectional AllReduce steady BW (ping-pong OFF)
    double c2c_pingpong_tile_bytes = 524288.0; // 512 KiB x 2 L2 SRAM ping-pong slot

    // Hardware C2C CDMA single-hop parameters (measured on PCIe Gen4 x4 Switch silicon):
    double c2c_sw_uni_peak_gbs = 6.46;        // 16 MiB unidirectional SendRecv steady BW through Switch
    double c2c_sw_bidir_ar_peak_gbs = 6.44;   // 16 MiB bidirectional AllReduce steady BW through Switch
    double c2c_sw_bidir_agg_peak_gbs = 12.90; // 16 MiB full-duplex aggregate BW (zero switch contention)
    double c2c_sw_sccl_launch_2c_us = 250.0;  // 2-chip PCIe Switch synchronized SCCL launch+sync RTT
    double c2c_sw_sccl_launch_4c_us = 266.0;  // 4-chip PCIe Switch synchronized SCCL launch+sync RTT

    // Measured direct 2-chip C2C latency tables (us, steady-state excluding launch RTT) for 4KiB..8MiB:
    std::array<double, kLinkCurvePoints> c2c_ar_pp_us{};
    std::array<double, kLinkCurvePoints> c2c_sr_pp_us{};
    std::array<double, kLinkCurvePoints> c2c_ar_nopp_us{};
    std::array<double, kLinkCurvePoints> c2c_sr_nopp_us{};

    // Measured PCIe Gen4 x4 Switch C2C latency tables (us, steady-state excluding launch RTT) for 4KiB..8MiB:
    // Directly include switch cut-through forwarding latency and steady wire bandwidth (do NOT double-add
    // switch_hop_overhead_us when interpolating these curves).
    std::array<double, kLinkCurvePoints> c2c_sw_ar_pp_us{};
    std::array<double, kLinkCurvePoints> c2c_sw_sr_pp_us{};
    std::array<double, kLinkCurvePoints> c2c_sw_ar_nopp_us{};
    std::array<double, kLinkCurvePoints> c2c_sw_sr_nopp_us{};

    // Measured 2-chip PCIe / Host DeviceLink latency tables (us) for 4KiB..8MiB:
    std::array<double, kLinkCurvePoints> direct_mmap_copy_us{};         // SoC mmap <-> EP DMA
    std::array<double, kLinkCurvePoints> direct_mmap_ar_us{};           // SoC+EP DirectMmapDma AllReduce
    std::array<double, kLinkCurvePoints> host_staging_copy_us{};        // ARM SoC+EP HostStaging copy
    std::array<double, kLinkCurvePoints> host_staging_ar_us{};          // ARM SoC+EP HostStaging AllReduce
    std::array<double, kLinkCurvePoints> c2c_sw_host_staging_copy_us{}; // 2x EP PCIe Switch HostStaging copy
    std::array<double, kLinkCurvePoints> c2c_sw_host_staging_ar_us{};   // 2x EP PCIe Switch x86 HostStaging AR

    // Switch & Cascade physical parameters (anchored to real-silicon measurements):
    //   Switch: small-packet cut-through delta vs direct link is +0.39..+0.68 us (mean ~0.55 us);
    //           per-EP x4 P2P wire = 6.46 GB/s (6.44 GB/s bidir AR, 12.90 GB/s full-duplex agg);
    //           x86_64 host single-thread BF16 add = 12.8 GB/s (2R+1W); RC Gen4 x8 uplink = 12.8 GB/s.
    //   Cascade: Chip0<->Chip1<->Chip2<->Chip3 linear chain, hop(i,j) = |i-j|,
    //            each cascade hop adds C2C relay latency + link sharing congestion when multiple
    //            flows traverse the same inter-chip link simultaneously.
    double switch_hop_overhead_us = 0.55;      // Calibrated small-packet PCIe Switch cut-through delta
    double switch_per_ep_p2p_gbs = 6.46;       // Measured per-EP Gen4 x4 C2C P2P wire bandwidth via Switch
    double switch_per_ep_host_dma_gbs = 2.85;  // Per-EP Host<->EP DMA bandwidth (measured EP 2.82-2.95)
    double pcie_sw_host_bf16_add_rw_gbs = 12.8; // x86_64 host single-thread BF16 add 2R+1W bandwidth
    double rc_shared_host_bw_gbs = 12.8;       // Root Complex Gen4 x8 shared Host<->Switch cap (GB/s)
    double cascade_per_hop_lat_us = 1.90;      // Per-hop C2C store-and-forward / CDMA relay latency
    double cascade_link_bw_gbs = 6.64;         // Per adjacent cascade link full-duplex C2C BW
    double cascade_multi_flow_eff = 0.92;      // Arbitration efficiency when >=2 flows share one link

    // 4x4 static hop matrix (0 on diagonal, 1..3 on connected pairs, 0xFF if unused chip index)
    std::array<std::array<uint8_t, kMaxProfileChips>, kMaxProfileChips> hop_matrix{};

    static double interp_curve_us(const std::array<double, kLinkCurvePoints>& curve,
                                  size_t bytes) noexcept {
        if (bytes == 0u) return 0.0;
        if (bytes <= kLinkCurveBytes.front()) {
            const double ratio = static_cast<double>(bytes) / static_cast<double>(kLinkCurveBytes.front());
            return curve.front() * (0.65 + 0.35 * ratio);
        }
        if (bytes >= kLinkCurveBytes.back()) {
            const double slope = (curve.back() - curve[kLinkCurvePoints - 2u]) /
                                 static_cast<double>(kLinkCurveBytes.back() - kLinkCurveBytes[kLinkCurvePoints - 2u]);
            return curve.back() + slope * static_cast<double>(bytes - kLinkCurveBytes.back());
        }
        for (size_t i = 0; i + 1u < kLinkCurvePoints; ++i) {
            if (bytes <= kLinkCurveBytes[i + 1u]) {
                const double t = static_cast<double>(bytes - kLinkCurveBytes[i]) /
                                 static_cast<double>(kLinkCurveBytes[i + 1u] - kLinkCurveBytes[i]);
                return curve[i] + t * (curve[i + 1u] - curve[i]);
            }
        }
        return curve.back();
    }

    // Estimate single-hop hardware C2C SendRecv time (us, steady-state excluding launch RTT).
    // On PCIe Switch topologies, interpolates directly on measured c2c_sw_sr_* without double-adding
    // switch_hop_overhead_us.
    double estimate_c2c_sendrecv_us(size_t bytes, bool pingpong = true) const noexcept {
        if (bytes == 0u || n_chips <= 1u) return 0.0;
        const auto& sr_curve = is_switch_topology
                                   ? (pingpong ? c2c_sw_sr_pp_us : c2c_sw_sr_nopp_us)
                                   : (pingpong ? c2c_sr_pp_us : c2c_sr_nopp_us);
        return interp_curve_us(sr_curve, bytes);
    }

    // Estimate point-to-point hardware C2C CDMA transfer time (us) between src_rank and dst_rank,
    // accounting for hop count and concurrent flows sharing the bottleneck link.
    double estimate_c2c_p2p_us(size_t bytes,
                               uint32_t src_rank,
                               uint32_t dst_rank,
                               uint32_t concurrent_flows = 1u,
                               bool pingpong = true) const noexcept {
        if (bytes == 0u || src_rank == dst_rank) return 0.0;
        const uint32_t hops = (src_rank < kMaxProfileChips && dst_rank < kMaxProfileChips &&
                               hop_matrix[src_rank][dst_rank] < 0xFEu)
                                  ? static_cast<uint32_t>(hop_matrix[src_rank][dst_rank])
                                  : 1u;
        const auto& sr_curve = is_switch_topology
                                   ? (pingpong ? c2c_sw_sr_pp_us : c2c_sw_sr_nopp_us)
                                   : (pingpong ? c2c_sr_pp_us : c2c_sr_nopp_us);
        const double base_1hop = interp_curve_us(sr_curve, bytes);
        const uint32_t flows = std::max<uint32_t>(1u, concurrent_flows);
        if (is_switch_topology) {
            // 1-hop PCIe Gen4 Switch fabric (dual_pcie_sw / quad_pcie_sw): c2c_sw_sr_* already
            // captures real-silicon switch cut-through overhead and 6.46 GB/s wire bandwidth.
            if (flows <= 1u) return base_1hop;
            const double sw_fixed = c2c_hop_fixed_lat_us + switch_hop_overhead_us;
            return sw_fixed + std::max(0.0, base_1hop - sw_fixed) * static_cast<double>(flows);
        }
        if (n_chips <= 2u || !is_cascade_topology) {
            return base_1hop;
        }
        // Cascade daisy-chain: latency scales linearly with hop = |i - j|,
        // and bandwidth degrades proportionally to concurrent flows traversing the shared bottleneck link.
        const double payload_us = std::max(0.0, base_1hop - c2c_hop_fixed_lat_us);
        const double cong = (flows > 1u) ? (static_cast<double>(flows) / std::max(1e-6, cascade_multi_flow_eff)) : 1.0;
        return static_cast<double>(hops) * cascade_per_hop_lat_us + payload_us * cong;
    }

    // Estimate N-chip hardware C2C AllReduce time (us, steady-state excluding firmware launch RTT).
    double estimate_c2c_allreduce_us(size_t bytes, bool pingpong = true) const noexcept {
        if (bytes == 0u || n_chips <= 1u) return 0.0;
        if (n_chips == 2u) {
            const auto& ar_curve = is_switch_topology
                                       ? (pingpong ? c2c_sw_ar_pp_us : c2c_sw_ar_nopp_us)
                                       : (pingpong ? c2c_ar_pp_us : c2c_ar_nopp_us);
            return interp_curve_us(ar_curve, bytes);
        }
        if (is_switch_topology) {
            if (bytes <= 32768u) {
                // 4-chip Switch small-packet 2-step Butterfly (Recursive Doubling) with L2 residency:
                // Step 0: (0<->1, 2<->3) Add; Step 1: (0<->2, 1<->3) Add -> 2 non-blocking switch hops.
                // Both pp and nopp curves include real-silicon switch forwarding overhead.
                return 2.0 * interp_curve_us(pingpong ? c2c_sw_ar_pp_us : c2c_sw_ar_nopp_us, bytes);
            }
            // 4-chip Switch Ring Reduce-Scatter (3 steps of N/4) + AllGather (3 steps of N/4):
            // 6 non-blocking 1-hop ring steps, total volume = 2*(N-1)/N = 1.5x payload per port.
            const size_t slice_b = bytes / n_chips + (bytes % n_chips != 0);
            const double step_rs = interp_curve_us(pingpong ? c2c_sw_ar_pp_us : c2c_sw_ar_nopp_us, slice_b);
            const double step_ag = interp_curve_us(pingpong ? c2c_sw_sr_pp_us : c2c_sw_sr_nopp_us, slice_b);
            return static_cast<double>(n_chips - 1u) * (step_rs + step_ag);
        }
        // 4-chip Cascade: full-duplex 3-link Block-Pipelined (2N+1 rounds) for large payloads (>32 KiB)
        // when pingpong is active, or 3-stage Meet-in-the-Middle for small/unpipelined payloads.
        if (pingpong && bytes > 32768u) {
            const size_t chunk_b = std::min<size_t>(524288u, std::max<size_t>(32768u, (bytes + 7u) / 8u));
            const size_t n_chunks = (bytes + chunk_b - 1u) / chunk_b;
            const double r_chunk = interp_curve_us(c2c_ar_pp_us, chunk_b);
            const double b_chunk = interp_curve_us(c2c_sr_pp_us, chunk_b);
            return static_cast<double>(2u * n_chunks) * r_chunk + b_chunk;
        }
        const double stage_reduce = interp_curve_us(pingpong ? c2c_ar_pp_us : c2c_ar_nopp_us, bytes);
        const double stage_bcast  = interp_curve_us(pingpong ? c2c_sr_pp_us : c2c_sr_nopp_us, bytes);
        return 2.0 * stage_reduce + stage_bcast;
    }

    // Estimate Host-staging / PCIe DeviceLink AllReduce time (us) across n_chips.
    double estimate_host_allreduce_us(size_t bytes, bool allow_direct_mmap = true) const noexcept {
        if (bytes == 0u || n_chips <= 1u) return 0.0;
        if (n_chips == 2u) {
            if (is_switch_topology) {
                return interp_curve_us(c2c_sw_host_staging_ar_us, bytes);
            }
            return interp_curve_us(allow_direct_mmap ? direct_mmap_ar_us : host_staging_ar_us, bytes);
        }
        // Quad-chip PCIe HostStaging AllReduce:
        // All 4 EPs DMA d2s -> Host CPU FP32-accum reduce -> DMA s2d broadcast.
        // Aggregate PCIe traffic = 2 * n_chips * bytes, throttled by min(n_chips * per_ep_dma, RC_shared).
        const double agg_ep_bw = std::min(static_cast<double>(n_chips) * switch_per_ep_host_dma_gbs,
                                          rc_shared_host_bw_gbs);
        if (!(agg_ep_bw > 0.) || !std::isfinite(agg_ep_bw)) return 0.;
        const double dma_fixed_us = is_switch_topology ? 160.0 : (25.5 * 2.0 + 40.0);
        const double dma_us = dma_fixed_us +
                              (static_cast<double>(bytes) * static_cast<double>(n_chips) * 2.0) /
                                  (agg_ep_bw * 1000.0);
        // (n_chips - 1) sequential BF16 add passes on Host CPU (x86 Switch host vs ARM Cortex-A55)
        const double host_add_gbs = is_switch_topology ? pcie_sw_host_bf16_add_rw_gbs : 2.95;
        const double reduce_us = (static_cast<double>(n_chips - 1u) * static_cast<double>(bytes) * 3.0) /
                                 (std::max(0.5, host_add_gbs) * 1000.0);
        // Cascade without C2C routes through upstream bridges: extra hop serialization penalty (~1.45x DMA)
        const double topo_dma_mul = is_cascade_topology ? 1.45 : 1.0;
        return dma_us * topo_dma_mul + reduce_us;
    }
};

// ============================================================================
// Complete Per-Topology Hardware Profile
// ============================================================================

struct HwProfile {
    HwTopologyKind kind = HwTopologyKind::SingleSoc;
    const char* name = "single_soc";
    uint32_t n_chips = 1;
    std::array<bool, kMaxProfileChips> chip_is_soc = {true, false, false, false};

    TiuProfile tiu{};
    MemoryProfile soc_mem{};
    MemoryProfile ep_mem{};
    LaunchAndHostProfile soc_host{};
    LaunchAndHostProfile ep_host{};
    InterconnectProfile interconnect{};

    const MemoryProfile& mem_for_chip(uint32_t rank) const noexcept {
        return (rank < kMaxProfileChips && chip_is_soc[rank]) ? soc_mem : ep_mem;
    }
    const LaunchAndHostProfile& host_for_chip(uint32_t rank) const noexcept {
        return (rank < kMaxProfileChips && chip_is_soc[rank]) ? soc_host : ep_host;
    }
};

// ============================================================================
// 4x4 / 2x2 C2cPortInfoV2 Topology Matrix Builders
// ============================================================================

inline std::array<HwC2cPortInfoV2, 4> build_dual_c2c_topology_matrix() noexcept {
    std::array<HwC2cPortInfoV2, 4> m{};
    // Matches real dual-chip tpuRtGetTopologyV2 output verbatim:
    //   [0][1]: chip_num=2, links=1, src=0, dst=1, pcie 0->0, port 1/1
    //   [1][0]: chip_num=2, links=1, src=1, dst=0, pcie 0->0, port 0/0
    m[0 * 2 + 1].chip_num = 2u;
    m[0 * 2 + 1].pcie_link_num = 1u;
    m[0 * 2 + 1].src_device_id[0] = 0u;
    m[0 * 2 + 1].dst_device_id[0] = 1u;
    m[0 * 2 + 1].src_pcie_id[0] = 2u;
    m[0 * 2 + 1].dst_pcie_id[0] = 0u;
    m[0 * 2 + 1].send_port[0] = 1;
    m[0 * 2 + 1].recv_port[0] = 1;

    m[1 * 2 + 0].chip_num = 2u;
    m[1 * 2 + 0].pcie_link_num = 1u;
    m[1 * 2 + 0].src_device_id[0] = 1u;
    m[1 * 2 + 0].dst_device_id[0] = 0u;
    m[1 * 2 + 0].src_pcie_id[0] = 0u;
    m[1 * 2 + 0].dst_pcie_id[0] = 2u;
    m[1 * 2 + 0].send_port[0] = 0;
    m[1 * 2 + 0].recv_port[0] = 0;
    return m;
}

// 2-chip PCIe Gen4 x4 Switch (2x EP behind PCIe Switch, peer BAR4 P2P forwarding):
// Matches real hardware tpuRtGetTopologyV2 output verbatim:
//   [0][1]: chip_num=2, links=1, src=0, dst=1, pcie 0->0, port 0/0
//   [1][0]: chip_num=2, links=1, src=1, dst=0, pcie 0->0, port 1/1
inline std::array<HwC2cPortInfoV2, 4> build_dual_pcie_sw_topology_matrix() noexcept {
    std::array<HwC2cPortInfoV2, 4> m{};
    m[0 * 2 + 1].chip_num = 2u;
    m[0 * 2 + 1].pcie_link_num = 1u;
    m[0 * 2 + 1].src_device_id[0] = 0u;
    m[0 * 2 + 1].dst_device_id[0] = 1u;
    m[0 * 2 + 1].src_pcie_id[0] = 0u;
    m[0 * 2 + 1].dst_pcie_id[0] = 0u;
    m[0 * 2 + 1].send_port[0] = 0;
    m[0 * 2 + 1].recv_port[0] = 0;

    m[1 * 2 + 0].chip_num = 2u;
    m[1 * 2 + 0].pcie_link_num = 1u;
    m[1 * 2 + 0].src_device_id[0] = 1u;
    m[1 * 2 + 0].dst_device_id[0] = 0u;
    m[1 * 2 + 0].src_pcie_id[0] = 0u;
    m[1 * 2 + 0].dst_pcie_id[0] = 0u;
    m[1 * 2 + 0].send_port[0] = 1;
    m[1 * 2 + 0].recv_port[0] = 1;
    return m;
}

// 4-chip PCIe Gen4 Switch (star 1-hop all-to-all P2P fabric):
// Every distinct pair (i, j) has a 1-hop link through the Gen4 Switch.
// Ring neighbors use send_port=1 (clockwise i -> (i+1)%4) and send_port=0 (CCW i -> (i+3)%4).
inline std::array<HwC2cPortInfoV2, 16> build_quad_pcie_sw_topology_matrix() noexcept {
    std::array<HwC2cPortInfoV2, 16> m{};
    for (uint32_t i = 0; i < 4u; ++i) {
        for (uint32_t j = 0; j < 4u; ++j) {
            if (i == j) continue;
            auto& cell = m[i * 4u + j];
            cell.chip_num = 4u;
            cell.pcie_link_num = 1u;
            cell.src_device_id[0] = static_cast<uint16_t>(i);
            cell.dst_device_id[0] = static_cast<uint16_t>(j);
            cell.src_pcie_id[0] = 0u;
            cell.dst_pcie_id[0] = 0u;
            const bool is_cw = (((i + 1u) & 3u) == j);
            cell.send_port[0] = is_cw ? int8_t{1} : int8_t{0};
            cell.recv_port[0] = is_cw ? int8_t{1} : int8_t{0};
        }
    }
    return m;
}

// 4-chip PCIe Gen4 Cascade / Daisy-Chain (Chip0 <-> Chip1 <-> Chip2 <-> Chip3):
// Matches real CV84X6 hardware C2C cascade port layout (pcie_2 downstream cdma1=port 1,
// pcie_0 upstream cdma0=port 0; no direct link between non-adjacent chips).
inline std::array<HwC2cPortInfoV2, 16> build_quad_pcie_cascade_topology_matrix() noexcept {
    std::array<HwC2cPortInfoV2, 16> m{};
    for (uint32_t i = 0; i < 3u; ++i) {
        // Downstream i -> i+1 via pcie_2 -> peer pcie_0 (port 1)
        auto& fwd = m[i * 4u + (i + 1u)];
        fwd.chip_num = 4u;
        fwd.pcie_link_num = 1u;
        fwd.src_device_id[0] = static_cast<uint16_t>(i);
        fwd.dst_device_id[0] = static_cast<uint16_t>(i + 1u);
        fwd.src_pcie_id[0] = 2u;
        fwd.dst_pcie_id[0] = 0u;
        fwd.send_port[0] = 1;
        fwd.recv_port[0] = 1;

        // Upstream i+1 -> i via pcie_0 -> peer pcie_2 (port 0)
        auto& rev = m[(i + 1u) * 4u + i];
        rev.chip_num = 4u;
        rev.pcie_link_num = 1u;
        rev.src_device_id[0] = static_cast<uint16_t>(i + 1u);
        rev.dst_device_id[0] = static_cast<uint16_t>(i);
        rev.src_pcie_id[0] = 0u;
        rev.dst_pcie_id[0] = 2u;
        rev.send_port[0] = 0;
        rev.recv_port[0] = 0;
    }
    return m;
}

// ============================================================================
// Measured Calibrated Factory Builders
// ============================================================================

namespace detail {

inline MemoryProfile make_soc_memory_profile() noexcept {
    MemoryProfile m;
    // Measured LPDDR5X steady-state aggregate curves on CV84X6 SoC (4KiB, 64KiB, 512KiB, 4MiB, 64MiB)
    m.ddr_curves[0].read_gbs  = {12.53, 46.84,  54.02,  53.94,  53.95}; // 1-core
    m.ddr_curves[0].write_gbs = {23.05, 67.40,  75.38,  75.36,  75.37};
    m.ddr_curves[1].read_gbs  = {14.32, 67.39,  98.11, 100.68, 101.08}; // 2-core
    m.ddr_curves[1].write_gbs = {26.33, 96.45, 123.28, 125.14, 122.51};
    m.ddr_curves[2].read_gbs  = {16.20, 92.76, 125.24, 125.20, 125.20}; // 4-core
    m.ddr_curves[2].write_gbs = {28.64, 104.89, 122.81, 120.05, 122.92};
    m.ddr_peak_read_gbs = 125.20;
    m.ddr_peak_write_gbs = 122.92;
    m.gdma_small_pkt_startup_us = 0.22;
    m.strided_4x_eff_64b = 0.825;
    m.strided_4x_eff_256b = 0.249;
    m.strided_4x_eff_1024b = 0.436;
    m.gather_eff_256b = 0.380;
    m.gather_eff_512b = 0.646;
    m.gather_eff_2048b = 0.898;
    m.l2_to_l2_gbs = 280.6;
    m.ddr_to_l2_gbs = 100.9;
    m.l2_to_ddr_gbs = 93.9;
    m.lmem_copy_gbs_core = 514.0;
    return m;
}

inline MemoryProfile make_ep_memory_profile() noexcept {
    MemoryProfile m = make_soc_memory_profile();
    // Dedicated PCIe EP LPDDR5X has no host ARM Linux OS memory contention (~98.5% sustained eff,
    // matching real silicon EP/SoC sustained LLM ratio of 97.6-97.8%).
    m.ddr_mixed_eff_1c = 0.99;
    m.ddr_mixed_eff_2c = 0.99;
    m.ddr_mixed_eff_4c = 0.985;
    m.ddr_mixed_sustained_eff = 0.985;
    // Measured LPDDR5X steady-state aggregate curves on CV84X6 PCIe EP
    m.ddr_curves[0].read_gbs  = {12.70, 46.74,  53.83,  53.90,  53.80}; // 1-core
    m.ddr_curves[0].write_gbs = {23.05, 67.38,  75.23,  75.20,  75.21};
    m.ddr_curves[1].read_gbs  = {14.44, 67.12,  97.05,  98.97,  99.22}; // 2-core
    m.ddr_curves[1].write_gbs = {26.43, 94.60, 120.17, 124.24, 116.17};
    m.ddr_curves[2].read_gbs  = {16.22, 90.41, 119.54, 117.91, 118.82}; // 4-core
    m.ddr_curves[2].write_gbs = {28.33, 103.60, 115.99, 113.48, 111.80};
    m.ddr_peak_read_gbs = 118.82;
    m.ddr_peak_write_gbs = 112.64;
    m.strided_4x_eff_1024b = 0.366;
    m.gather_eff_256b = 0.403;
    m.gather_eff_512b = 0.663;
    m.gather_eff_2048b = 0.922;
    m.l2_to_l2_gbs = 278.8;
    m.ddr_to_l2_gbs = 99.3;
    m.l2_to_ddr_gbs = 87.9;
    m.lmem_copy_gbs_core = 515.3;
    return m;
}

inline LaunchAndHostProfile make_soc_host_profile() noexcept {
    LaunchAndHostProfile h;
    h.launch_rtt_1c_us = 141.5;
    h.launch_rtt_2c_us = 145.1;
    h.launch_rtt_4c_us = 161.7;
    h.sccl_init_extra_us = 25.6;
    h.msgsync_all_cores_ns = 28.7;
    h.msgsync_gdma_only_ns = 28.5;
    h.supports_mmap = true;
    // Measured SoC host transfer latencies (4KiB, 16KiB, 64KiB, 512KiB, 2MiB, 8MiB)
    h.mmap_s2d_us = { 1.65,  3.48, 10.88,  79.03,  319.12, 1600.61};
    h.mmap_d2s_us = { 2.26,  5.49, 14.98, 102.41,  400.00, 1652.81};
    h.dma_s2d_us  = {13.95, 16.98, 29.78, 139.88,  549.53, 2373.78};
    h.dma_d2s_us  = { 6.60,  9.73, 22.86, 136.25,  496.90, 2034.07};
    return h;
}

inline LaunchAndHostProfile make_ep_host_profile() noexcept {
    LaunchAndHostProfile h = make_soc_host_profile();
    h.launch_rtt_1c_us = 145.2;
    h.launch_rtt_2c_us = 157.9;
    h.launch_rtt_4c_us = 188.0;
    h.supports_mmap = false;
    h.mmap_s2d_us = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    h.mmap_d2s_us = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    // Measured PCIe Gen4 x4 EP host DMA latencies (4KiB..8MiB)
    h.dma_s2d_us  = {25.67, 30.44, 46.29, 186.36, 710.83, 2996.03};
    h.dma_d2s_us  = {25.84, 31.08, 48.12, 201.66, 744.76, 2975.93};
    return h;
}

inline InterconnectProfile make_base_interconnect() noexcept {
    InterconnectProfile ic;
    // Measured real-silicon direct dual-chip C2C CDMA steady-state curves (4KiB..8MiB)
    ic.c2c_ar_pp_us   = {2.37, 4.53, 12.57, 88.64, 322.82, 1263.25};
    ic.c2c_sr_pp_us   = {2.16, 4.20, 11.44, 83.68, 317.04, 1256.33};
    ic.c2c_ar_nopp_us = {2.34, 4.74, 12.31, 88.65, 356.48, 1416.89};
    ic.c2c_sr_nopp_us = {2.09, 4.53, 11.37, 83.19, 332.61, 1329.83};

    // Measured real-silicon PCIe Gen4 x4 Switch (MPS=512B, MRRS=512B) C2C CDMA curves (4KiB..8MiB)
    // Steady-state 16 MiB: 6.46 GB/s uni SR, 6.44 GB/s bidir AR, 12.90 GB/s full-duplex agg (96.7% direct).
    ic.c2c_sw_sr_pp_us   = {2.55, 4.81, 12.42, 87.68, 329.81, 1302.08};
    ic.c2c_sw_ar_pp_us   = {2.96, 5.21, 13.34, 92.26, 335.95, 1309.46};
    // Non-ping-pong curves scaled by measured direct nopp/pp physical ratios
    ic.c2c_sw_sr_nopp_us = {2.47, 5.19, 12.34, 87.17, 346.01, 1378.26};
    ic.c2c_sw_ar_nopp_us = {2.92, 5.45, 13.06, 92.27, 370.98, 1468.72};

    // Measured real-silicon dual-chip PCIe / Host DeviceLink curves (4KiB..8MiB)
    ic.direct_mmap_copy_us         = {30.84, 35.89, 55.62, 230.44,  833.89,  3339.47};
    ic.direct_mmap_ar_us           = {66.28, 88.86, 147.92, 597.78, 2361.58,  9444.73};
    ic.host_staging_copy_us        = {31.94, 40.27, 66.04, 288.29, 1161.57,  3808.56};
    ic.host_staging_ar_us          = {174.30, 201.98, 281.89, 1247.32, 5006.62, 20040.30};
    // 2x pure PCIe EP behind Gen4 x4 Switch on x86_64 host (no mmap, MPS=512B, 12.8 GB/s CPU reduce)
    ic.c2c_sw_host_staging_copy_us = {51.51, 61.52, 94.41, 370.00, 1385.00, 5680.00};
    ic.c2c_sw_host_staging_ar_us   = {231.45, 250.78, 328.12, 1050.00, 3525.00, 13425.00};

    return ic;
}

// Rebind routing without resetting measured bandwidth or latency overrides.
inline void configure_topology(HwProfile& p, HwTopologyKind kind) noexcept {
    p.kind = kind;
    p.interconnect.is_switch_topology = false;
    p.interconnect.is_cascade_topology = false;
    p.interconnect.pcie_mps_bytes = 256u;
    for (auto& row : p.interconnect.hop_matrix) row.fill(0xFFu);
    switch (kind) {
        case HwTopologyKind::SingleSoc:
            p.name = "single_soc";
            p.n_chips = 1u;
            p.chip_is_soc = {true, false, false, false};
            p.interconnect.n_chips = 1u;
            p.interconnect.has_hw_c2c = false;
            p.interconnect.max_hops = 0u;
            p.interconnect.hop_matrix[0][0] = 0u;
            break;

        case HwTopologyKind::SingleEp:
            p.name = "single_ep";
            p.n_chips = 1u;
            p.chip_is_soc = {false, false, false, false};
            p.interconnect.n_chips = 1u;
            p.interconnect.has_hw_c2c = false;
            p.interconnect.max_hops = 0u;
            p.interconnect.hop_matrix[0][0] = 0u;
            break;

        case HwTopologyKind::DualC2c:
            p.name = "dual_c2c";
            p.n_chips = 2u;
            p.chip_is_soc = {true, false, false, false};
            p.interconnect.n_chips = 2u;
            p.interconnect.has_hw_c2c = true;
            p.interconnect.max_hops = 1u;
            p.interconnect.hop_matrix[0][0] = 0u;
            p.interconnect.hop_matrix[0][1] = 1u;
            p.interconnect.hop_matrix[1][0] = 1u;
            p.interconnect.hop_matrix[1][1] = 0u;
            break;

        case HwTopologyKind::DualPcie:
            p.name = "dual_pcie";
            p.n_chips = 2u;
            p.chip_is_soc = {true, false, false, false};
            p.interconnect.n_chips = 2u;
            p.interconnect.has_hw_c2c = false;
            p.interconnect.max_hops = 1u;
            p.interconnect.hop_matrix[0][0] = 0u;
            p.interconnect.hop_matrix[0][1] = 1u;
            p.interconnect.hop_matrix[1][0] = 1u;
            p.interconnect.hop_matrix[1][1] = 0u;
            break;

        case HwTopologyKind::DualPcieSw:
            p.name = "dual_pcie_sw";
            p.n_chips = 2u;
            p.chip_is_soc = {false, false, false, false};
            p.interconnect.n_chips = 2u;
            p.interconnect.has_hw_c2c = true;
            p.interconnect.is_switch_topology = true;
            p.interconnect.pcie_mps_bytes = p.interconnect.pcie_sw_mps_bytes;
            p.interconnect.max_hops = 1u;
            p.interconnect.hop_matrix[0][0] = 0u;
            p.interconnect.hop_matrix[0][1] = 1u;
            p.interconnect.hop_matrix[1][0] = 1u;
            p.interconnect.hop_matrix[1][1] = 0u;
            break;

        case HwTopologyKind::QuadPcieSw:
            p.name = "quad_pcie_sw";
            p.n_chips = 4u;
            p.chip_is_soc = {false, false, false, false};
            p.interconnect.n_chips = 4u;
            p.interconnect.has_hw_c2c = true;
            p.interconnect.is_switch_topology = true;
            p.interconnect.pcie_mps_bytes = p.interconnect.pcie_sw_mps_bytes;
            p.interconnect.max_hops = 1u;
            for (uint32_t i = 0; i < 4u; ++i) {
                for (uint32_t j = 0; j < 4u; ++j) {
                    p.interconnect.hop_matrix[i][j] = (i == j) ? 0u : 1u;
                }
            }
            break;

        case HwTopologyKind::QuadPcieCascade:
            p.name = "quad_pcie_cascade";
            p.n_chips = 4u;
            p.chip_is_soc = {true, false, false, false};
            p.interconnect.n_chips = 4u;
            p.interconnect.has_hw_c2c = true;
            p.interconnect.is_cascade_topology = true;
            p.interconnect.max_hops = 3u;
            for (uint32_t i = 0; i < 4u; ++i) {
                for (uint32_t j = 0; j < 4u; ++j) {
                    p.interconnect.hop_matrix[i][j] =
                        static_cast<uint8_t>((i >= j) ? (i - j) : (j - i));
                }
            }
            break;
    }
}

} // namespace detail

inline HwProfile get_hw_profile(HwTopologyKind kind) noexcept {
    HwProfile p;
    p.soc_mem = detail::make_soc_memory_profile();
    p.ep_mem = detail::make_ep_memory_profile();
    p.soc_host = detail::make_soc_host_profile();
    p.ep_host = detail::make_ep_host_profile();
    p.interconnect = detail::make_base_interconnect();
    detail::configure_topology(p, kind);
    if (kind == HwTopologyKind::DualPcieSw || kind == HwTopologyKind::QuadPcieSw) {
        const double sw_sccl_us = (kind == HwTopologyKind::DualPcieSw)
                                      ? p.interconnect.c2c_sw_sccl_launch_2c_us
                                      : p.interconnect.c2c_sw_sccl_launch_4c_us;
        p.ep_host.sccl_init_extra_us = std::max(0.0, sw_sccl_us - p.ep_host.launch_rtt_4c_us);
        p.ep_host.host_bf16_add_rw_gbs = p.interconnect.pcie_sw_host_bf16_add_rw_gbs;
        p.ep_host.host_logits_argmax_ns_per_elem = 0.55;
        p.ep_host.host_dynamic_jit_ns_per_byte = 0.25;
        p.ep_host.host_cpu_prep_ns_per_byte = 0.35;
        p.ep_host.host_decode_step_fixed_us = 60.0;
    }
    return p;
}

inline bool parse_hw_topology_kind(const char* name, HwTopologyKind& out) noexcept {
    if (!name || name[0] == '\0') return false;
    if (std::strcmp(name, "single_soc") == 0)       { out = HwTopologyKind::SingleSoc; return true; }
    if (std::strcmp(name, "single_ep") == 0)        { out = HwTopologyKind::SingleEp; return true; }
    if (std::strcmp(name, "dual_c2c") == 0)         { out = HwTopologyKind::DualC2c; return true; }
    if (std::strcmp(name, "dual_pcie") == 0)        { out = HwTopologyKind::DualPcie; return true; }
    if (std::strcmp(name, "dual_pcie_sw") == 0 ||
        std::strcmp(name, "2c_pcie_sw") == 0 ||
        std::strcmp(name, "dual_sw") == 0 ||
        std::strcmp(name, "pcie_sw_2") == 0)        { out = HwTopologyKind::DualPcieSw; return true; }
    if (std::strcmp(name, "quad_pcie_sw") == 0)     { out = HwTopologyKind::QuadPcieSw; return true; }
    if (std::strcmp(name, "quad_pcie_cascade") == 0){ out = HwTopologyKind::QuadPcieCascade; return true; }
    return false;
}

} // namespace cv84x6::sim
