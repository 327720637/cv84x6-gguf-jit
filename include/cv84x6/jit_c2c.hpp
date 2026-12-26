#pragma once

// SPDX-License-Identifier: Apache-2.0
//
// CV84X6 N-Chip (2-chip & 4-chip) Hardware C2C CDMA Collective Primitives.
// Preserves 100% bit-exact behavior of legacy 2-chip primitives declared in
// cv84x6/isa.hpp while extending TP=4 / PP=4 execution to 4-chip Ring/Switch
// and 4-chip PCIe Cascade topologies.

#include "cv84x6/isa.hpp"
#include "cv84x6/runtime.hpp"

#include <cstdint>

namespace cv84x6 {

enum class C2cAllReduceAlgo : uint8_t {
    Ring    = 0, // 4-chip PCIe Switch: 2-step Butterfly (<=32 KiB) or 6-step L2 Ping-Pong Ring (>32 KiB)
    Cascade = 1, // 4-chip PCIe Cascade (0<->1<->2<->3): L2-resident 3-stage or full-duplex Block-Pipelined
};

// Small-payload threshold (16384 BF16 elems = 32 KiB) for 4-chip Switch 2-step Butterfly
// with L2 SRAM residency, covering all decode hidden sizes (H=2048..8192).
constexpr uint32_t kC2c4ChipButterflyMaxElems = 16384u;

// High flag bit on MoeRouterTopKConfig::router_shard_rank indicating 4-chip Cascade topology
// (bits [7:0] hold logical rank in [0..3]; absent flag selects Switch Ring AllGather).
constexpr uint32_t kRouterShardCascadeFlag = 0x100u;

// Emit 4-chip BF16 AllReduce (Sum) over hardware C2C CDMA links into `cmd` for logical `rank` in [0..3].
// - Ring (Switch) mode:
//     * <= 32 KiB: 2-step Recursive-Doubling Butterfly (0<->1,2<->3 then 0<->2,1<->3) with L2 SRAM
//       residency (skips inter-step DDR->L2 staging and 8-engine barriers).
//     * >  32 KiB: 3-step Reduce-Scatter + 3-step AllGather with 512 KiB x 2 L2 SRAM ping-pong.
// - Cascade mode (strictly 1-hop adjacent 0<->1<->2<->3, zero 3<->0 link):
//     * <= 32 KiB: L2-resident 3-stage Meet-in-the-Middle (0->1 & 3->2, 1<->2, 1->0 & 2->3).
//     * >  32 KiB: Full-duplex 3-link Block-Pipelined Cascade with 512 KiB x 2 L2 SRAM ping-pong
//       (2N+1 rounds vs 3N; overlaps Stage-2 broadcast on reverse link with Stage-0 gather).
void emit_c2c_allreduce_4chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              C2cAllReduceAlgo algo,
                              uint8_t ddr_tag,
                              uint64_t src_off,
                              uint64_t dst_off,
                              uint32_t n_elems,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier = false);

// Return the exact number of CDMA commands emitted by emit_c2c_allreduce_4chip for (algo, rank, n_elems).
// Allows multi-rank C2C Prefill segment chunkers to align Cascade edge vs inner flush boundaries identically.
uint32_t c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo algo,
                                       uint32_t rank,
                                       uint32_t n_elems) noexcept;

// Generic N-chip (N=2 or N=4) BF16 AllReduce dispatcher.
// N=2 delegates verbatim to emit_c2c_allreduce_bf16_2chip (100% zero regression).
void emit_c2c_allreduce_bf16_nchip(MultiCoreCmdBuffer& cmd,
                                   size_t n_ranks,
                                   uint32_t rank,
                                   C2cTopologyKind topo_kind,
                                   uint8_t ddr_tag,
                                   uint64_t src_off,
                                   uint64_t dst_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq,
                                   bool skip_start_barrier = false);

// Generic N-chip (N=2 or N=4) bit-exact hardware C2C Broadcast (Rank 0 DDR -> Ranks 1..N-1 DDR).
// N=2 delegates verbatim to emit_c2c_broadcast_2chip.
// N=4 uses 2-step Butterfly broadcast on QuadSwitch and 3-stage adjacent broadcast on QuadCascade.
void emit_c2c_broadcast_nchip(MultiCoreCmdBuffer& cmd,
                              size_t n_ranks,
                              uint32_t rank,
                              C2cTopologyKind topo_kind,
                              uint8_t ddr_tag,
                              uint64_t off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier = false);

// Generic N-chip (N=2 or N=4) bit-exact FP32 AllGather of contiguous [N * shard_elems] vectors
// (Rank r initially holds [base_off + r * shard_elems * 4, shard_elems]; after completion all N ranks
// hold identical full [N * shard_elems] FP32 vectors). N=2 delegates verbatim to emit_c2c_exchange_halves_f32_2chip.
void emit_c2c_allgather_f32_nchip(MultiCoreCmdBuffer& cmd,
                                  size_t n_ranks,
                                  uint32_t rank,
                                  C2cTopologyKind topo_kind,
                                  uint8_t ddr_tag,
                                  uint64_t base_off,
                                  uint32_t shard_elems,
                                  uint16_t& msg,
                                  uint32_t& c2c_seq,
                                  bool skip_start_barrier = false);

} // namespace cv84x6
