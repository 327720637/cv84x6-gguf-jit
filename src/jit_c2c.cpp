#include "cv84x6/jit_c2c.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace cv84x6 {

void emit_c2c_allreduce_bf16_2chip(MultiCoreCmdBuffer& cmd,
                                   uint8_t ddr_tag,
                                   uint64_t src_off,
                                   uint64_t dst_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq,
                                   bool skip_start_barrier) {
    if (n_elems == 0u) return;
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_bf16_2chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_bf16_2chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    // Tile through CV84X6's 1 MiB on-chip L2 SRAM using <= 512 KiB BF16 per chunk.
    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 BF16 = 512 KiB
    constexpr uint64_t kL2HalfBytes = kL2SramSizeBytes / 2u; // 512 KiB ping-pong slot size
    static_assert(static_cast<uint64_t>(kMaxChunkElems) * 2ULL <= kL2HalfBytes,
                  "C2C AllReduce tile exceeds half L2 SRAM capacity");
    // For tiny decode payloads (<= 16 KiB, covering H up to 8192), Core 3 alone stages
    // DDR <-> L2 SRAM so both 4-core GDMA-only barriers around CDMA are completely eliminated!
    constexpr uint32_t kSingleCoreCopyMaxElems = 8192u;

    auto next_barrier_msg = [&]() -> uint16_t {
        // Keep all-cores barrier IDs strictly in [0x18, kC2cGdmaBarrierBase), disjoint from
        // GDMA-only C2C barriers (0x2A..0x2B) and CDMA sync IDs (0x2C..0x2F).
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    // Synchronize all 4 cores (BDC + GDMA) before reading DDR partial sums into L2 SRAM
    // unless the caller already ended the preceding producer with an all-cores barrier.
    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    const uint32_t n_chunks = div_up(n_elems, kMaxChunkElems);
    const char* no_pp = std::getenv("CV84X6_NO_C2C_PINGPONG");
    const bool use_pingpong = (n_chunks >= 2u) && (!no_pp || no_pp[0] == '\0' || no_pp[0] == '0');

    auto emit_4core_stage = [&](uint32_t chunk_idx, uint64_t l2_addr) {
        const uint32_t elem_off = chunk_idx * kMaxChunkElems;
        const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
        const uint32_t q = chunk_elems / kCoreNum;
        const uint32_t rem = chunk_elems % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t cnt = q + (c < rem ? 1u : 0u);
            if (cnt == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
            const uint64_t ddr_byte = src_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte);
            dg.dst_addr = l2_addr + local_byte;
            cmd.core(c).emit_dma_general(dg);
        }
    };

    auto emit_4core_drain = [&](uint32_t chunk_idx, uint64_t l2_addr) {
        const uint32_t elem_off = chunk_idx * kMaxChunkElems;
        const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
        const uint32_t q = chunk_elems / kCoreNum;
        const uint32_t rem = chunk_elems % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t cnt = q + (c < rem ? 1u : 0u);
            if (cnt == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
            const uint64_t ddr_byte = dst_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = l2_addr + local_byte;
            dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte);
            cmd.core(c).emit_dma_general(dg);
        }
    };

    if (use_pingpong) {
        // Double-buffered 512 KiB x 2 L2 SRAM ping-pong pipeline:
        // Overlaps DDR<->L2 GDMA staging/drain on slot ((k+1)&1) with CDMA C2C Send+RecvAdd on slot (k&1),
        // and replaces (n_chunks - 1) full 8-engine barriers with lightweight 4-core GDMA barriers.
        const uint16_t gdma_pre = kC2cGdmaBarrierBase;
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);

        // Prologue: stage chunk 0 into L2[0] and kick off CDMA chunk 0.
        // Use gdma_post (0x2B) here so consecutive 4-core GDMA barriers strictly alternate
        // 0x2B (prologue) -> 0x2A (k=0 stage) -> 0x2B (k=0 post) -> 0x2A (k=1 stage) -> ...
        // and never reuse the same hardware message counter back-to-back!
        emit_4core_stage(0u, kL2SramBaseAddr);
        cmd.emit_gdma_only_barrier(gdma_post);
        {
            const uint8_t ccl_pre0 = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre0, 2u);
            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_pre0, 2u);
            cdma.emit_tx_wait_msg(ccl_pre0, 2u);
            cdma.emit_nop();
        }

        for (uint32_t k = 0; k < n_chunks; ++k) {
            const uint32_t elem_off = k * kMaxChunkElems;
            const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
            const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kL2HalfBytes;
            const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((k + 1u) & 1u) * kL2HalfBytes;
            const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

            // CDMA runs chunk k on cur_l2
            CdmaSendDesc sd;
            sd.intr_en = 1;
            sd.stride_enable = 1;
            sd.nchw_copy = 1;
            sd.src_data_format = DmaFormat::Bf16;
            sd.psum_op = 1;
            sd.n_elems = chunk_elems;
            sd.src_addr = make_tagged_addr(ddr_tag, src_off + static_cast<uint64_t>(elem_off) * 2ULL);
            cdma.emit_send(sd);

            CdmaRecvDesc rd;
            rd.intr_en = 0;
            rd.stride_enable = 1;
            rd.nchw_copy = 0;
            rd.dst_data_format = DmaFormat::Bf16;
            rd.reduce_op = CdmaReduceOp::Add;
            rd.n_elems = chunk_elems;
            rd.dst_addr = cur_l2;
            cdma.emit_recv(rd);

            // Concurrently on all 4 GDMAs (using alt_l2, completely disjoint from cur_l2!):
            // 1) drain reduced chunk k-1 from alt_l2 -> DDR
            if (k > 0u) {
                emit_4core_drain(k - 1u, alt_l2);
            }
            // 2) stage next chunk k+1 from DDR -> alt_l2
            if (k + 1u < n_chunks) {
                const uint32_t next_elems = std::min(kMaxChunkElems, n_elems - (k + 1u) * kMaxChunkElems);
                if (k > 0u) {
                    const uint32_t prev_elems = std::min(kMaxChunkElems, n_elems - (k - 1u) * kMaxChunkElems);
                    if (next_elems != prev_elems) {
                        // Uneven tail slice changes per-core L2 offsets; drain all cores before overwriting alt_l2
                        // without reusing gdma_pre back-to-back.
                        cmd.emit_all_cores_barrier(next_barrier_msg());
                    }
                }
                emit_4core_stage(k + 1u, alt_l2);
                cmd.emit_gdma_only_barrier(gdma_pre);
            }

            // Wait for CDMA chunk k to finish reducing into cur_l2
            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_post, 2u);
            cdma.emit_tx_wait_msg(ccl_post, 2u);
            cdma.emit_nop();
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

            ++c2c_seq;

            // Immediately kick off CDMA chunk k+1 on alt_l2 (already staged & barriered!)
            if (k + 1u < n_chunks) {
                const uint8_t next_ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
                cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(next_ccl_pre, 2u);
                cdma.emit_nop();
                cdma.emit_tx_send_msg(next_ccl_pre, 2u);
                cdma.emit_tx_wait_msg(next_ccl_pre, 2u);
                cdma.emit_nop();
            }

            // Confirm to all 4 GDMAs that cur_l2 is ready to drain
            cmd.emit_gdma_only_barrier(gdma_post);
        }

        // Epilogue: drain final chunk (n_chunks - 1) from L2 -> DDR and full 8-engine barrier
        const uint64_t last_l2 = kL2SramBaseAddr + static_cast<uint64_t>((n_chunks - 1u) & 1u) * kL2HalfBytes;
        emit_4core_drain(n_chunks - 1u, last_l2);
        cmd.emit_all_cores_barrier(next_barrier_msg());
        return;
    }

    for (uint32_t elem_off = 0; elem_off < n_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
        const bool single_core_copy = (chunk_elems <= kSingleCoreCopyMaxElems);
        const uint16_t gdma_pre = kC2cGdmaBarrierBase;
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        // 1. DDR -> L2 SRAM staging via DMA_general (single Core 3 for <= 8 KiB, parallel 4-core for larger).
        if (single_core_copy) {
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = chunk_elems;
            dg.src_addr = make_tagged_addr(ddr_tag, src_off + static_cast<uint64_t>(elem_off) * 2ULL);
            dg.dst_addr = kL2SramBaseAddr;
            cmd.core(kCoreNum - 1u).emit_dma_general(dg);
        } else {
            const uint32_t q = chunk_elems / kCoreNum;
            const uint32_t rem = chunk_elems % kCoreNum;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                const uint32_t cnt = q + (c < rem ? 1u : 0u);
                if (cnt == 0u) continue;
                const uint32_t local_elem = c * q + std::min(c, rem);
                const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
                const uint64_t ddr_byte = src_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = cnt;
                dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte);
                dg.dst_addr = kL2SramBaseAddr + local_byte;
                cmd.core(c).emit_dma_general(dg);
            }
            // 2. All 4 GDMAs confirm L2 SRAM staging is complete (cnt = 4).
            cmd.emit_gdma_only_barrier(gdma_pre);
        }

        // 3. Core 3 GDMA <-> CDMA pre-handshake (cnt = 2).
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        // 4. Hardware C2C exchange + in-flight BF16 ADD reduction into L2 SRAM.
        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 1;
        sd.n_elems = chunk_elems;
        sd.src_addr = make_tagged_addr(ddr_tag, src_off + static_cast<uint64_t>(elem_off) * 2ULL);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Add;
        rd.n_elems = chunk_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        // 5. CDMA <-> Core 3 GDMA post-handshake (cnt = 2).
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

        // 6-7. L2 SRAM -> DDR write-back via DMA_general.
        if (single_core_copy) {
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = chunk_elems;
            dg.src_addr = kL2SramBaseAddr;
            dg.dst_addr = make_tagged_addr(ddr_tag, dst_off + static_cast<uint64_t>(elem_off) * 2ULL);
            cmd.core(kCoreNum - 1u).emit_dma_general(dg);
        } else {
            // All 4 GDMAs confirm hardware reduction finished (cnt = 4).
            cmd.emit_gdma_only_barrier(gdma_post);
            const uint32_t q = chunk_elems / kCoreNum;
            const uint32_t rem = chunk_elems % kCoreNum;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                const uint32_t cnt = q + (c < rem ? 1u : 0u);
                if (cnt == 0u) continue;
                const uint32_t local_elem = c * q + std::min(c, rem);
                const uint64_t local_byte = static_cast<uint64_t>(local_elem) * 2ULL;
                const uint64_t ddr_byte = dst_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL;

                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = cnt;
                dg.src_addr = kL2SramBaseAddr + local_byte;
                dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte);
                cmd.core(c).emit_dma_general(dg);
            }
        }

        // 8. Full 8-engine barrier: guarantees L2 SRAM is drained before the next chunk
        //    (when tiling > 512 KiB) and guarantees all cores' BDC+GDMA observe reduced DDR.
        cmd.emit_all_cores_barrier(next_barrier_msg());
        ++c2c_seq;
    }
}

void emit_c2c_broadcast_2chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              uint8_t ddr_tag,
                              uint64_t off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier) {
    if (n_bytes == 0u) return;
    if ((n_bytes & 1u) != 0u) {
        throw std::invalid_argument("emit_c2c_broadcast_2chip requires even n_bytes");
    }
    if (rank > 1u) {
        throw std::invalid_argument("emit_c2c_broadcast_2chip requires rank in {0, 1}");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_broadcast_2chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_broadcast_2chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 x 2B = 512 KiB
    constexpr uint32_t kSingleCoreCopyMaxElems = 8192u; // <= 16 KiB via Core 3 alone (zero GDMA-only barriers)
    const uint32_t total_elems = n_bytes / 2u;

    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    for (uint32_t elem_off = 0; elem_off < total_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
        const bool single_core_copy = (chunk_elems <= kSingleCoreCopyMaxElems);
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        // 1. Core 3 GDMA <-> CDMA pre-handshake (cnt = 2).
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        // 2. Bit-exact C2C Nop transfer (Rank 0 DDR -> Rank 1 L2 SRAM; Rank 0 ignores received L2 data).
        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 0;
        sd.n_elems = chunk_elems;
        sd.src_addr = make_tagged_addr(ddr_tag, off + static_cast<uint64_t>(elem_off) * 2ULL);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Nop;
        rd.n_elems = chunk_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        // 3. CDMA <-> Core 3 GDMA post-handshake (cnt = 2).
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

        // 4. Rank 1 writes L2 SRAM -> DDR (Rank 0 already holds the exact source buffer in DDR).
        if (rank == 1u) {
            if (single_core_copy) {
                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = chunk_elems;
                dg.src_addr = kL2SramBaseAddr;
                dg.dst_addr = make_tagged_addr(ddr_tag, off + static_cast<uint64_t>(elem_off) * 2ULL);
                cmd.core(kCoreNum - 1u).emit_dma_general(dg);
            } else {
                cmd.emit_gdma_only_barrier(gdma_post);
                const uint32_t q = chunk_elems / kCoreNum;
                const uint32_t rem = chunk_elems % kCoreNum;
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    const uint32_t cnt = q + (c < rem ? 1u : 0u);
                    if (cnt == 0u) continue;
                    const uint32_t local_elem = c * q + std::min(c, rem);
                    DmaGeneralDesc dg;
                    dg.src_data_format = DmaFormat::Bf16;
                    dg.src_wsize = cnt;
                    dg.src_addr = kL2SramBaseAddr + static_cast<uint64_t>(local_elem) * 2ULL;
                    dg.dst_addr = make_tagged_addr(ddr_tag, off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL);
                    cmd.core(c).emit_dma_general(dg);
                }
            }
        }

        cmd.emit_all_cores_barrier(next_barrier_msg());
        ++c2c_seq;
    }
}

void emit_c2c_send_recv_2chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              uint8_t src_tag,
                              uint64_t src_off,
                              uint8_t dst_tag,
                              uint64_t dst_off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier) {
    if (n_bytes == 0u) return;
    if ((n_bytes & 1u) != 0u) {
        throw std::invalid_argument("emit_c2c_send_recv_2chip requires even n_bytes");
    }
    if (rank > 1u) {
        throw std::invalid_argument("emit_c2c_send_recv_2chip requires rank in {0, 1}");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_send_recv_2chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (src_tag < kTagCoeff || src_tag > kTagUserEnd || dst_tag < kTagCoeff || dst_tag > kTagUserEnd) {
        throw std::invalid_argument("emit_c2c_send_recv_2chip invalid DDR tag");
    }

    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 512 KiB BF16
    constexpr uint64_t kL2HalfBytes = kL2SramSizeBytes / 2u;
    constexpr uint32_t kSingleCoreCopyMaxElems = 8192u; // <= 16 KiB via Core 3 alone
    const uint32_t total_elems = n_bytes / 2u;

    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    const uint32_t n_chunks = div_up(total_elems, kMaxChunkElems);
    const char* no_pp = std::getenv("CV84X6_NO_C2C_PINGPONG");
    const bool use_pingpong = (n_chunks >= 2u) && (!no_pp || no_pp[0] == '\0' || no_pp[0] == '0');

    auto emit_4core_drain = [&](uint32_t chunk_idx, uint64_t l2_addr) {
        const uint32_t elem_off = chunk_idx * kMaxChunkElems;
        const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
        const uint32_t q = chunk_elems / kCoreNum;
        const uint32_t rem = chunk_elems % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t cnt = q + (c < rem ? 1u : 0u);
            if (cnt == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = l2_addr + static_cast<uint64_t>(local_elem) * 2ULL;
            dg.dst_addr = make_tagged_addr(dst_tag, dst_off + static_cast<uint64_t>(elem_off + local_elem) * 2ULL);
            cmd.core(c).emit_dma_general(dg);
        }
    };

    const uint8_t tx_tag = (rank == 0u) ? src_tag : dst_tag;
    const uint64_t tx_base = (rank == 0u) ? src_off : dst_off;

    if (use_pingpong) {
        // Double-buffered 512 KiB x 2 L2 SRAM ping-pong unidirectional transfer:
        // Rank 1 overlaps L2->DDR drain of chunk (k-1) on alt_l2 with CDMA Recv of chunk k on cur_l2.
        // Strictly alternates GDMA-only barrier IDs (0x2A / 0x2B) across consecutive chunks.
        const uint16_t gdma_bar[2] = {
            kC2cGdmaBarrierBase,
            static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u),
        };
        uint32_t gdma_bar_parity = 0u;
        {
            const uint8_t ccl_pre0 = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre0, 2u);
            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_pre0, 2u);
            cdma.emit_tx_wait_msg(ccl_pre0, 2u);
            cdma.emit_nop();
        }
        for (uint32_t k = 0; k < n_chunks; ++k) {
            const uint32_t elem_off = k * kMaxChunkElems;
            const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
            const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kL2HalfBytes;
            const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((k + 1u) & 1u) * kL2HalfBytes;
            const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

            CdmaSendDesc sd;
            sd.intr_en = 1;
            sd.stride_enable = 1;
            sd.nchw_copy = 1;
            sd.src_data_format = DmaFormat::Bf16;
            sd.psum_op = 0;
            sd.n_elems = chunk_elems;
            sd.src_addr = make_tagged_addr(tx_tag, tx_base + static_cast<uint64_t>(elem_off) * 2ULL);
            cdma.emit_send(sd);

            CdmaRecvDesc rd;
            rd.intr_en = 0;
            rd.stride_enable = 1;
            rd.nchw_copy = 0;
            rd.dst_data_format = DmaFormat::Bf16;
            rd.reduce_op = CdmaReduceOp::Nop;
            rd.n_elems = chunk_elems;
            rd.dst_addr = cur_l2;
            cdma.emit_recv(rd);

            // Rank 1 concurrently drains chunk k-1 from alt_l2 -> DDR while CDMA fills cur_l2.
            if (rank == 1u && k > 0u) {
                emit_4core_drain(k - 1u, alt_l2);
                if (k + 1u < n_chunks) {
                    // Ensure alt_l2 drain completes before CDMA reuses alt_l2 on chunk k+1.
                    cmd.emit_gdma_only_barrier(gdma_bar[gdma_bar_parity & 1u]);
                    ++gdma_bar_parity;
                }
            }

            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_post, 2u);
            cdma.emit_tx_wait_msg(ccl_post, 2u);
            cdma.emit_nop();
            cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

            ++c2c_seq;

            if (k + 1u < n_chunks) {
                const uint8_t next_ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
                cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(next_ccl_pre, 2u);
                cdma.emit_nop();
                cdma.emit_tx_send_msg(next_ccl_pre, 2u);
                cdma.emit_tx_wait_msg(next_ccl_pre, 2u);
                cdma.emit_nop();
            }

            if (rank == 1u) {
                cmd.emit_gdma_only_barrier(gdma_bar[gdma_bar_parity & 1u]);
                ++gdma_bar_parity;
            }
        }
        if (rank == 1u) {
            const uint64_t last_l2 = kL2SramBaseAddr + static_cast<uint64_t>((n_chunks - 1u) & 1u) * kL2HalfBytes;
            emit_4core_drain(n_chunks - 1u, last_l2);
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
        return;
    }

    for (uint32_t elem_off = 0; elem_off < total_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
        const bool single_core_copy = (chunk_elems <= kSingleCoreCopyMaxElems);
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 0;
        sd.n_elems = chunk_elems;
        sd.src_addr = make_tagged_addr(tx_tag, tx_base + static_cast<uint64_t>(elem_off) * 2ULL);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Nop;
        rd.n_elems = chunk_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

        if (rank == 1u) {
            if (single_core_copy) {
                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = chunk_elems;
                dg.src_addr = kL2SramBaseAddr;
                dg.dst_addr = make_tagged_addr(dst_tag, dst_off + static_cast<uint64_t>(elem_off) * 2ULL);
                cmd.core(kCoreNum - 1u).emit_dma_general(dg);
            } else {
                cmd.emit_gdma_only_barrier(gdma_post);
                emit_4core_drain(elem_off / kMaxChunkElems, kL2SramBaseAddr);
            }
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
        ++c2c_seq;
    }
}

void emit_c2c_exchange_halves_f32_2chip(MultiCoreCmdBuffer& cmd,
                                        uint32_t rank,
                                        uint8_t ddr_tag,
                                        uint64_t base_off,
                                        uint32_t half_elems,
                                        uint16_t& msg,
                                        uint32_t& c2c_seq,
                                        bool skip_start_barrier) {
    if (half_elems == 0u) return;
    if (rank > 1u) {
        throw std::invalid_argument("emit_c2c_exchange_halves_f32_2chip requires rank in {0, 1}");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_exchange_halves_f32_2chip requires 4-core full-chip topology");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_exchange_halves_f32_2chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    const uint64_t half_bytes = static_cast<uint64_t>(half_elems) * sizeof(float);
    if (half_bytes > kL2SramSizeBytes / 2u) {
        throw std::invalid_argument("emit_c2c_exchange_halves_f32_2chip exceeds single L2 SRAM tile");
    }
    const uint32_t n_u16 = half_elems * 2u;
    const uint64_t send_off = base_off + (rank == 0u ? 0ULL : half_bytes);
    const uint64_t recv_off = base_off + (rank == 0u ? half_bytes : 0ULL);

    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
    const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);
    auto& cdma = cmd.cdma();

    cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
    cdma.emit_nop();
    cdma.emit_tx_send_msg(ccl_pre, 2u);
    cdma.emit_tx_wait_msg(ccl_pre, 2u);
    cdma.emit_nop();

    CdmaSendDesc sd;
    sd.intr_en = 1;
    sd.stride_enable = 1;
    sd.nchw_copy = 1;
    sd.src_data_format = DmaFormat::Bf16;
    sd.psum_op = 0;
    sd.n_elems = n_u16;
    sd.src_addr = make_tagged_addr(ddr_tag, send_off);
    cdma.emit_send(sd);

    CdmaRecvDesc rd;
    rd.intr_en = 0;
    rd.stride_enable = 1;
    rd.nchw_copy = 0;
    rd.dst_data_format = DmaFormat::Bf16;
    rd.reduce_op = CdmaReduceOp::Nop;
    rd.n_elems = n_u16;
    rd.dst_addr = kL2SramBaseAddr;
    cdma.emit_recv(rd);

    cdma.emit_nop();
    cdma.emit_tx_send_msg(ccl_post, 2u);
    cdma.emit_tx_wait_msg(ccl_post, 2u);
    cdma.emit_nop();
    cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);

    DmaGeneralDesc dg;
    dg.src_data_format = DmaFormat::Bf16;
    dg.src_wsize = n_u16;
    dg.src_addr = kL2SramBaseAddr;
    dg.dst_addr = make_tagged_addr(ddr_tag, recv_off);
    cmd.core(kCoreNum - 1u).emit_dma_general(dg);

    cmd.emit_all_cores_barrier(next_barrier_msg());
    ++c2c_seq;
}

C2cPrefillChunkPolicy resolve_c2c_prefill_chunk_policy(uint32_t M,
                                                       size_t n_layers,
                                                       int env_chunk_layers) {
    C2cPrefillChunkPolicy policy;
    if (M <= kC2cPrefillDecodeThresholdM || n_layers <= 1u) {
        // Decode (M <= 8) must remain 100% single-launch fused all-layers (zero extra launch tax).
        policy.enabled = false;
        policy.max_layers_per_seg = 0u;
        return policy;
    }
    policy.enabled = true;
    const uint32_t layers_u32 = static_cast<uint32_t>(
        std::min<size_t>(n_layers, static_cast<size_t>(UINT32_MAX)));
    if (env_chunk_layers > 0) {
        policy.max_layers_per_seg = std::min<uint32_t>(
            static_cast<uint32_t>(env_chunk_layers), layers_u32);
    } else {
        policy.max_layers_per_seg = std::min<uint32_t>(
            kDefaultC2cPrefillChunkLayers, layers_u32);
    }
    policy.max_cmds_per_core = kDefaultC2cPrefillMaxCmdsPerCore;
    policy.max_cdma_cmds = kDefaultC2cPrefillMaxCdmaCmds;
    return policy;
}

bool should_flush_c2c_prefill_segment(const MultiCoreCmdBuffer& cmd,
                                      uint32_t seg_layers,
                                      const C2cPrefillChunkPolicy& policy) {
    if (!policy.enabled || seg_layers == 0u) return false;
    if (policy.max_layers_per_seg > 0u && seg_layers >= policy.max_layers_per_seg) {
        return true;
    }
    if (policy.max_cdma_cmds > 0u && cmd.cdma().cmd_count() >= policy.max_cdma_cmds) {
        return true;
    }
    if (policy.max_cmds_per_core > 0u) {
        for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
            if (cmd.core(c).bdc_cmd_count() >= policy.max_cmds_per_core ||
                cmd.core(c).gdma_cmd_count() >= policy.max_cmds_per_core) {
                return true;
            }
        }
    }
    return false;
}

uint32_t choose_c2c_prefill_token_cap(uint32_t M,
                                      uint32_t streams,
                                      size_t n_layers,
                                      int env_cap) {
    if (M == 0u) return 0u;
    const uint32_t s = std::max<uint32_t>(1u, streams);
    uint32_t cap = 512u;
    if (env_cap >= 32) {
        cap = static_cast<uint32_t>(std::clamp(env_cap, 32, 512));
    } else if (s > 1u && n_layers >= kC2cDeepModelMinLayers) {
        // Multi-stream deep Prefill: narrow block cap to <= 256 tokens to halve L2 SRAM
        // AllReduce tiling rounds and neuron_ion peak footprint while keeping streams == 1 at 512.
        cap = 256u;
    }
    uint32_t bounded = std::min<uint32_t>(M, cap);
    if (s > 1u) {
        const uint32_t tps = std::max<uint32_t>(1u, bounded / s);
        bounded = std::min<uint32_t>(M, tps * s);
    }
    return std::max<uint32_t>(1u, bounded);
}

namespace {

bool c2c_env_disabled(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v && v[0] != '\0' && v[0] != '0';
}

uint32_t cascade_pipe_chunk_cap(uint32_t n_elems) noexcept {
    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 BF16 = 512 KiB
    const uint32_t target = align_up(div_up(n_elems, 8u), 64u);
    return std::min(kMaxChunkElems, std::max<uint32_t>(16384u, target));
}

} // namespace

uint32_t c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo algo,
                                       uint32_t rank,
                                       uint32_t n_elems) noexcept {
    if (n_elems == 0u || rank >= 4u) return 0u;
    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u);
    constexpr uint32_t kCmdsPerRound = 10u; // nop, send_msg, wait_msg, nop, send, recv, nop, send_msg, wait_msg, nop
    const bool allow_pp = !c2c_env_disabled("CV84X6_NO_C2C_PINGPONG");
    const bool allow_bf = !c2c_env_disabled("CV84X6_NO_C2C_BUTTERFLY");
    const bool allow_cas_pipe = allow_pp && !c2c_env_disabled("CV84X6_NO_C2C_CASCADE_PIPE");
    const bool is_inner = (rank == 1u || rank == 2u);

    if (algo == C2cAllReduceAlgo::Ring && allow_bf && n_elems <= kC2c4ChipButterflyMaxElems) {
        return 2u * kCmdsPerRound;
    }
    if (algo == C2cAllReduceAlgo::Cascade || n_elems < 4u) {
        if (allow_cas_pipe && n_elems > kC2c4ChipButterflyMaxElems) {
            const uint32_t cap = cascade_pipe_chunk_cap(n_elems);
            const uint32_t n_chunks = div_up(n_elems, cap);
            const uint32_t rounds = is_inner ? (2u * n_chunks + 1u) : (n_chunks + 1u);
            return rounds * kCmdsPerRound;
        }
        const uint32_t n_chunks = div_up(n_elems, kMaxChunkElems);
        const uint32_t rounds_per_chunk = is_inner ? 3u : 2u;
        return n_chunks * rounds_per_chunk * kCmdsPerRound;
    }
    const uint32_t slice0 = n_elems / 4u + ((n_elems % 4u) != 0u ? 1u : 0u);
    const uint32_t n_tiles = div_up(slice0, kMaxChunkElems);
    return 6u * n_tiles * kCmdsPerRound;
}

void emit_c2c_allreduce_4chip(MultiCoreCmdBuffer& cmd,
                              uint32_t rank,
                              C2cAllReduceAlgo algo,
                              uint8_t ddr_tag,
                              uint64_t src_off,
                              uint64_t dst_off,
                              uint32_t n_elems,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier) {
    if (n_elems == 0u) return;
    if (rank >= 4u) {
        throw std::invalid_argument("emit_c2c_allreduce_4chip requires rank in [0..3]");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_4chip requires 4-core full-chip topology (core_start=0, num_cores=4)");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument(
            "emit_c2c_allreduce_4chip invalid DDR tag: " + std::to_string(ddr_tag));
    }

    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 BF16 = 512 KiB
    constexpr uint64_t kL2HalfBytes = kL2SramSizeBytes / 2u;                           // 512 KiB ping-pong slot
    constexpr uint32_t kSingleCoreCopyMaxElems = 8192u;
    const uint16_t gdma_bar[2] = {
        kC2cGdmaBarrierBase,
        static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u),
    };
    uint32_t gdma_bar_parity = 0u;
    auto emit_gdma_bar = [&]() {
        cmd.emit_gdma_only_barrier(gdma_bar[gdma_bar_parity & 1u]);
        ++gdma_bar_parity;
    };

    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    const bool allow_pp = !c2c_env_disabled("CV84X6_NO_C2C_PINGPONG");
    const bool allow_bf = !c2c_env_disabled("CV84X6_NO_C2C_BUTTERFLY");
    const bool allow_cas_pipe = allow_pp && !c2c_env_disabled("CV84X6_NO_C2C_CASCADE_PIPE");

    auto emit_4core_stage_l2 = [&](uint64_t ddr_byte_off, uint32_t cnt, uint64_t l2_addr) {
        const uint32_t q = cnt / kCoreNum;
        const uint32_t rem = cnt % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t lc = q + (c < rem ? 1u : 0u);
            if (lc == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = lc;
            dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte_off + static_cast<uint64_t>(local_elem) * 2ULL);
            dg.dst_addr = l2_addr + static_cast<uint64_t>(local_elem) * 2ULL;
            cmd.core(c).emit_dma_general(dg);
        }
    };

    auto emit_4core_drain_l2 = [&](uint64_t ddr_byte_off, uint32_t cnt, uint64_t l2_addr) {
        const uint32_t q = cnt / kCoreNum;
        const uint32_t rem = cnt % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            const uint32_t lc = q + (c < rem ? 1u : 0u);
            if (lc == 0u) continue;
            const uint32_t local_elem = c * q + std::min(c, rem);
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = lc;
            dg.src_addr = l2_addr + static_cast<uint64_t>(local_elem) * 2ULL;
            dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte_off + static_cast<uint64_t>(local_elem) * 2ULL);
            cmd.core(c).emit_dma_general(dg);
        }
    };

    auto emit_single_stage_l2 = [&](uint64_t ddr_byte_off, uint32_t cnt, uint64_t l2_addr) {
        DmaGeneralDesc dg;
        dg.src_data_format = DmaFormat::Bf16;
        dg.src_wsize = cnt;
        dg.src_addr = make_tagged_addr(ddr_tag, ddr_byte_off);
        dg.dst_addr = l2_addr;
        cmd.core(kCoreNum - 1u).emit_dma_general(dg);
    };

    auto emit_single_drain_l2 = [&](uint64_t ddr_byte_off, uint32_t cnt, uint64_t l2_addr) {
        DmaGeneralDesc dg;
        dg.src_data_format = DmaFormat::Bf16;
        dg.src_wsize = cnt;
        dg.src_addr = l2_addr;
        dg.dst_addr = make_tagged_addr(ddr_tag, ddr_byte_off);
        cmd.core(kCoreNum - 1u).emit_dma_general(dg);
    };

    auto emit_cdma_pre = [&]() {
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();
    };

    auto emit_cdma_post = [&]() {
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);
        ++c2c_seq;
    };

    auto emit_cdma_xfer = [&](uint64_t send_ddr_off, uint32_t send_elems, uint8_t psum_op,
                              uint32_t recv_elems, uint64_t recv_l2_addr, CdmaReduceOp reduce_op) {
        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = psum_op;
        sd.n_elems = send_elems;
        sd.src_addr = make_tagged_addr(ddr_tag, send_ddr_off);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = reduce_op;
        rd.n_elems = recv_elems;
        rd.dst_addr = recv_l2_addr;
        cdma.emit_recv(rd);
    };

    // ========================================================================
    // Path 1: 4-Chip Switch Small-Packet 2-Step Butterfly + L2 SRAM Residency
    //   Step 0: (0 <-> 1) and (2 <-> 3) bidirectional Add -> L2[0] holds S01 / S23
    //   Step 1: (0 <-> 2) and (1 <-> 3) bidirectional Add directly into resident L2[0]
    //   Zero inter-step DDR->L2 re-staging and zero inter-step 8-engine barriers!
    // ========================================================================
    if (algo == C2cAllReduceAlgo::Ring && allow_bf && n_elems <= kC2c4ChipButterflyMaxElems) {
        const bool single_core = (n_elems <= kSingleCoreCopyMaxElems);

        // Step 0: stage src_off -> L2[0], exchange (0<->1, 2<->3), drain S01/S23 -> dst_off (keep L2[0] resident!)
        if (single_core) {
            emit_single_stage_l2(src_off, n_elems, kL2SramBaseAddr);
        } else {
            emit_4core_stage_l2(src_off, n_elems, kL2SramBaseAddr);
            emit_gdma_bar();
        }
        emit_cdma_pre();
        emit_cdma_xfer(src_off, n_elems, 1u, n_elems, kL2SramBaseAddr, CdmaReduceOp::Add);
        emit_cdma_post();
        if (single_core) {
            emit_single_drain_l2(dst_off, n_elems, kL2SramBaseAddr);
        } else {
            emit_gdma_bar();
            emit_4core_drain_l2(dst_off, n_elems, kL2SramBaseAddr);
            emit_gdma_bar();
        }

        // Step 1: L2[0] ALREADY holds S01/S23; exchange (0<->2, 1<->3) directly into resident L2[0]!
        emit_cdma_pre();
        emit_cdma_xfer(dst_off, n_elems, 1u, n_elems, kL2SramBaseAddr, CdmaReduceOp::Add);
        emit_cdma_post();
        if (single_core) {
            emit_single_drain_l2(dst_off, n_elems, kL2SramBaseAddr);
        } else {
            emit_gdma_bar();
            emit_4core_drain_l2(dst_off, n_elems, kL2SramBaseAddr);
        }

        cmd.emit_all_cores_barrier(next_barrier_msg());
        return;
    }

    // ========================================================================
    // Path 2 & 3: 4-Chip Cascade (0<->1<->2<->3, strictly adjacent 1-hop links)
    // ========================================================================
    if (algo == C2cAllReduceAlgo::Cascade || n_elems < 4u) {
        const bool is_inner = (rank == 1u || rank == 2u);

        // Path 2: Full-Duplex 3-Link Block-Pipelined Cascade + 512 KiB x 2 L2 SRAM Ping-Pong (> 32 KiB)
        //   Outer links (0<->1, 2<->3) simultaneously gather chunk k (Add) AND broadcast S[k-1] (Nop),
        //   cutting Cascade CDMA rounds from 3N -> 2N+1 (approaching the 2.0x linear-chain bisection bound),
        //   keeping S01[k]/S23[k] L2-resident across Outer->Inner, and overlapping DDR<->L2 via L2 Ping-Pong!
        if (allow_cas_pipe && n_elems > kC2c4ChipButterflyMaxElems) {
            const uint32_t chunk_cap = cascade_pipe_chunk_cap(n_elems);
            const uint32_t n_chunks = div_up(n_elems, chunk_cap);
            auto c_off_b = [&](uint32_t k) -> uint64_t {
                return static_cast<uint64_t>(k) * chunk_cap * 2ULL;
            };
            auto c_cnt = [&](uint32_t k) -> uint32_t {
                return std::min(chunk_cap, n_elems - k * chunk_cap);
            };

            if (!is_inner) {
                // Edge ranks (0, 3): N+1 Outer rounds; overlap L2->DDR drain of S[k-2] on alt_l2 with round k CDMA!
                for (uint32_t k = 0; k <= n_chunks; ++k) {
                    const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kL2HalfBytes;
                    const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((k + 1u) & 1u) * kL2HalfBytes;
                    const uint32_t send_idx = (k < n_chunks) ? k : (n_chunks - 1u);
                    const uint32_t recv_idx = (k > 0u) ? (k - 1u) : 0u;
                    const uint8_t psum = (k < n_chunks) ? 1u : 0u;

                    emit_cdma_pre();
                    emit_cdma_xfer(src_off + c_off_b(send_idx), c_cnt(send_idx), psum,
                                   c_cnt(recv_idx), cur_l2, CdmaReduceOp::Nop);
                    if (k >= 2u) {
                        emit_4core_drain_l2(dst_off + c_off_b(k - 2u), c_cnt(k - 2u), alt_l2);
                        emit_gdma_bar();
                    }
                    emit_cdma_post();
                    if (k >= 1u) {
                        emit_gdma_bar();
                    }
                }
                const uint64_t last_l2 = kL2SramBaseAddr + static_cast<uint64_t>(n_chunks & 1u) * kL2HalfBytes;
                emit_4core_drain_l2(dst_off + c_off_b(n_chunks - 1u), c_cnt(n_chunks - 1u), last_l2);
                cmd.emit_all_cores_barrier(next_barrier_msg());
                return;
            }

            // Inner ranks (1, 2): 2N+1 alternating Outer/Inner rounds with L2 residency + L2 Ping-Pong!
            emit_4core_stage_l2(src_off + c_off_b(0u), c_cnt(0u), kL2SramBaseAddr);
            emit_gdma_bar();
            for (uint32_t k = 0; k < n_chunks; ++k) {
                const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kL2HalfBytes;
                const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((k + 1u) & 1u) * kL2HalfBytes;
                const uint32_t ck_cnt = c_cnt(k);

                // Outer Round k: receive edge chunk k (Add into pre-staged cur_l2) while sending S[k-1] back!
                emit_cdma_pre();
                if (k == 0u) {
                    emit_cdma_xfer(src_off + c_off_b(0u), ck_cnt, 0u, ck_cnt, cur_l2, CdmaReduceOp::Add);
                } else {
                    emit_cdma_xfer(dst_off + c_off_b(k - 1u), c_cnt(k - 1u), 0u, ck_cnt, cur_l2, CdmaReduceOp::Add);
                }
                emit_cdma_post();
                emit_gdma_bar();
                emit_4core_drain_l2(dst_off + c_off_b(k), ck_cnt, cur_l2);
                emit_gdma_bar();

                // Inner Round k (1 <-> 2): cur_l2 STILL holds S01[k]/S23[k] resident!
                // Concurrently pre-stage chunk k+1 into disjoint alt_l2 while 1<->2 runs on CDMA!
                emit_cdma_pre();
                emit_cdma_xfer(dst_off + c_off_b(k), ck_cnt, 1u, ck_cnt, cur_l2, CdmaReduceOp::Add);
                if (k + 1u < n_chunks) {
                    emit_4core_stage_l2(src_off + c_off_b(k + 1u), c_cnt(k + 1u), alt_l2);
                    emit_gdma_bar();
                }
                emit_cdma_post();
                emit_gdma_bar();
                emit_4core_drain_l2(dst_off + c_off_b(k), ck_cnt, cur_l2);
                emit_gdma_bar();
            }

            // Final Outer Round N: broadcast final chunk S[N-1] -> edge rank
            const uint32_t last_cnt = c_cnt(n_chunks - 1u);
            const uint64_t dummy_l2 = kL2SramBaseAddr + static_cast<uint64_t>(n_chunks & 1u) * kL2HalfBytes;
            emit_cdma_pre();
            emit_cdma_xfer(dst_off + c_off_b(n_chunks - 1u), last_cnt, 0u, last_cnt, dummy_l2, CdmaReduceOp::Nop);
            emit_cdma_post();
            cmd.emit_all_cores_barrier(next_barrier_msg());
            return;
        }

        // Path 3: L2-Resident 3-Stage Meet-in-the-Middle Cascade (small packets <= 32 KiB, or pingpong disabled)
        for (uint32_t elem_off = 0; elem_off < n_elems; elem_off += kMaxChunkElems) {
            const uint32_t chunk = std::min(kMaxChunkElems, n_elems - elem_off);
            const bool single_core = (chunk <= kSingleCoreCopyMaxElems);
            const uint64_t s_off_b = src_off + static_cast<uint64_t>(elem_off) * 2ULL;
            const uint64_t d_off_b = dst_off + static_cast<uint64_t>(elem_off) * 2ULL;

            // Stage 0 (Edge -> Inner): 0 -> 1 & 3 -> 2 Add into L2[0] (stays resident on Inner for Stage 1!)
            if (is_inner) {
                if (single_core) {
                    emit_single_stage_l2(s_off_b, chunk, kL2SramBaseAddr);
                } else {
                    emit_4core_stage_l2(s_off_b, chunk, kL2SramBaseAddr);
                    emit_gdma_bar();
                }
            }
            emit_cdma_pre();
            emit_cdma_xfer(s_off_b, chunk, is_inner ? 0u : 1u,
                           chunk, kL2SramBaseAddr,
                           is_inner ? CdmaReduceOp::Add : CdmaReduceOp::Nop);
            emit_cdma_post();
            if (is_inner) {
                if (single_core) {
                    emit_single_drain_l2(d_off_b, chunk, kL2SramBaseAddr);
                } else {
                    emit_gdma_bar();
                    emit_4core_drain_l2(d_off_b, chunk, kL2SramBaseAddr);
                    emit_gdma_bar();
                }
            }

            // Stage 1 (Inner <-> Inner): 1 <-> 2 bidirectional Add into resident L2[0] (zero DDR->L2!)
            if (is_inner) {
                emit_cdma_pre();
                emit_cdma_xfer(d_off_b, chunk, 1u, chunk, kL2SramBaseAddr, CdmaReduceOp::Add);
                emit_cdma_post();
                if (single_core) {
                    emit_single_drain_l2(d_off_b, chunk, kL2SramBaseAddr);
                } else {
                    emit_gdma_bar();
                    emit_4core_drain_l2(d_off_b, chunk, kL2SramBaseAddr);
                    emit_gdma_bar();
                }
            }

            // Stage 2 (Inner -> Edge): 1 -> 0 & 2 -> 3 Nop broadcast
            emit_cdma_pre();
            emit_cdma_xfer(is_inner ? d_off_b : s_off_b, chunk, 0u, chunk, kL2SramBaseAddr, CdmaReduceOp::Nop);
            emit_cdma_post();
            if (!is_inner) {
                if (single_core) {
                    emit_single_drain_l2(d_off_b, chunk, kL2SramBaseAddr);
                } else {
                    emit_gdma_bar();
                    emit_4core_drain_l2(d_off_b, chunk, kL2SramBaseAddr);
                }
            }
            if (elem_off + chunk < n_elems) {
                cmd.emit_all_cores_barrier(next_barrier_msg());
            }
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
        return;
    }

    // ========================================================================
    // Path 4: 4-Chip Switch Large-Packet Ring (3-Step RS + 3-Step AG) with 512 KiB x 2 L2 Ping-Pong
    // ========================================================================
    if (src_off != dst_off) {
        for (uint32_t elem_off = 0; elem_off < n_elems; elem_off += kMaxChunkElems) {
            const uint32_t chunk = std::min(kMaxChunkElems, n_elems - elem_off);
            if (chunk <= kSingleCoreCopyMaxElems) {
                emit_single_stage_l2(src_off + static_cast<uint64_t>(elem_off) * 2ULL, chunk, kL2SramBaseAddr);
                emit_single_drain_l2(dst_off + static_cast<uint64_t>(elem_off) * 2ULL, chunk, kL2SramBaseAddr);
            } else {
                emit_4core_stage_l2(src_off + static_cast<uint64_t>(elem_off) * 2ULL, chunk, kL2SramBaseAddr);
                emit_gdma_bar();
                emit_4core_drain_l2(dst_off + static_cast<uint64_t>(elem_off) * 2ULL, chunk, kL2SramBaseAddr);
                emit_gdma_bar();
            }
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    std::array<uint32_t, 4> slice_off{};
    std::array<uint32_t, 4> slice_cnt{};
    const uint32_t q4 = n_elems / 4u;
    const uint32_t r4 = n_elems % 4u;
    for (uint32_t s = 0; s < 4u; ++s) {
        slice_cnt[s] = q4 + (s < r4 ? 1u : 0u);
        slice_off[s] = s * q4 + std::min(s, r4);
    }

    // Use uniform n_tiles across all 4 ranks with balanced per-slice sub-chunks so every tile has > 0 elems.
    const uint32_t n_tiles = div_up(slice_cnt[0], kMaxChunkElems);
    auto sub_off = [&](uint32_t s, uint32_t t) -> uint64_t {
        const uint32_t q = slice_cnt[s] / n_tiles;
        const uint32_t rem = slice_cnt[s] % n_tiles;
        const uint32_t local = t * q + std::min(t, rem);
        return dst_off + static_cast<uint64_t>(slice_off[s] + local) * 2ULL;
    };
    auto sub_cnt = [&](uint32_t s, uint32_t t) -> uint32_t {
        const uint32_t q = slice_cnt[s] / n_tiles;
        const uint32_t rem = slice_cnt[s] % n_tiles;
        return q + (t < rem ? 1u : 0u);
    };

    // Phase 1: 3 Reduce-Scatter steps (with 512 KiB x 2 L2 SRAM ping-pong for multi-tile steps)
    for (uint32_t step = 0; step < 3u; ++step) {
        const uint32_t send_s = (rank + 4u - step) & 3u;
        const uint32_t recv_s = (rank + 3u - step) & 3u;
        if (allow_pp && n_tiles >= 2u) {
            // Prologue: stage tile 0 into L2[0] and kick off CDMA tile 0
            emit_4core_stage_l2(sub_off(recv_s, 0u), sub_cnt(recv_s, 0u), kL2SramBaseAddr);
            emit_gdma_bar();
            emit_cdma_pre();

            for (uint32_t t = 0; t < n_tiles; ++t) {
                const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(t & 1u) * kL2HalfBytes;
                const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((t + 1u) & 1u) * kL2HalfBytes;
                emit_cdma_xfer(sub_off(send_s, t), sub_cnt(send_s, t), 1u,
                               sub_cnt(recv_s, t), cur_l2, CdmaReduceOp::Add);
                if (t > 0u) {
                    emit_4core_drain_l2(sub_off(recv_s, t - 1u), sub_cnt(recv_s, t - 1u), alt_l2);
                }
                if (t + 1u < n_tiles) {
                    if (t > 0u && sub_cnt(recv_s, t + 1u) != sub_cnt(recv_s, t - 1u)) {
                        emit_gdma_bar();
                    }
                    emit_4core_stage_l2(sub_off(recv_s, t + 1u), sub_cnt(recv_s, t + 1u), alt_l2);
                    emit_gdma_bar();
                }
                emit_cdma_post();
                if (t + 1u < n_tiles) {
                    emit_cdma_pre();
                }
                emit_gdma_bar();
            }
            const uint64_t last_l2 = kL2SramBaseAddr + static_cast<uint64_t>((n_tiles - 1u) & 1u) * kL2HalfBytes;
            emit_4core_drain_l2(sub_off(recv_s, n_tiles - 1u), sub_cnt(recv_s, n_tiles - 1u), last_l2);
            emit_gdma_bar();
        } else {
            for (uint32_t t = 0; t < n_tiles; ++t) {
                const uint32_t scnt = sub_cnt(send_s, t);
                const uint32_t rcnt = sub_cnt(recv_s, t);
                const bool scopy = (rcnt <= kSingleCoreCopyMaxElems);
                if (scopy) {
                    emit_single_stage_l2(sub_off(recv_s, t), rcnt, kL2SramBaseAddr);
                } else {
                    emit_4core_stage_l2(sub_off(recv_s, t), rcnt, kL2SramBaseAddr);
                    emit_gdma_bar();
                }
                emit_cdma_pre();
                emit_cdma_xfer(sub_off(send_s, t), scnt, 1u, rcnt, kL2SramBaseAddr, CdmaReduceOp::Add);
                emit_cdma_post();
                if (scopy) {
                    emit_single_drain_l2(sub_off(recv_s, t), rcnt, kL2SramBaseAddr);
                } else {
                    emit_gdma_bar();
                    emit_4core_drain_l2(sub_off(recv_s, t), rcnt, kL2SramBaseAddr);
                    emit_gdma_bar();
                }
            }
        }
    }

    // Phase 2: 3 AllGather steps (with 512 KiB x 2 L2 SRAM ping-pong for multi-tile steps)
    for (uint32_t step = 0; step < 3u; ++step) {
        const uint32_t send_s = (rank + 5u - step) & 3u;
        const uint32_t recv_s = (rank + 4u - step) & 3u;
        const bool is_final_step = (step == 2u);
        if (allow_pp && n_tiles >= 2u) {
            emit_cdma_pre();
            for (uint32_t t = 0; t < n_tiles; ++t) {
                const uint64_t cur_l2 = kL2SramBaseAddr + static_cast<uint64_t>(t & 1u) * kL2HalfBytes;
                const uint64_t alt_l2 = kL2SramBaseAddr + static_cast<uint64_t>((t + 1u) & 1u) * kL2HalfBytes;
                emit_cdma_xfer(sub_off(send_s, t), sub_cnt(send_s, t), 0u,
                               sub_cnt(recv_s, t), cur_l2, CdmaReduceOp::Nop);
                if (t > 0u) {
                    emit_4core_drain_l2(sub_off(recv_s, t - 1u), sub_cnt(recv_s, t - 1u), alt_l2);
                    if (t + 1u < n_tiles) {
                        emit_gdma_bar();
                    }
                }
                emit_cdma_post();
                if (t + 1u < n_tiles) {
                    emit_cdma_pre();
                }
                emit_gdma_bar();
            }
            const uint64_t last_l2 = kL2SramBaseAddr + static_cast<uint64_t>((n_tiles - 1u) & 1u) * kL2HalfBytes;
            emit_4core_drain_l2(sub_off(recv_s, n_tiles - 1u), sub_cnt(recv_s, n_tiles - 1u), last_l2);
            if (!is_final_step) {
                emit_gdma_bar();
            }
        } else {
            for (uint32_t t = 0; t < n_tiles; ++t) {
                const uint32_t scnt = sub_cnt(send_s, t);
                const uint32_t rcnt = sub_cnt(recv_s, t);
                const bool scopy = (rcnt <= kSingleCoreCopyMaxElems);
                emit_cdma_pre();
                emit_cdma_xfer(sub_off(send_s, t), scnt, 0u, rcnt, kL2SramBaseAddr, CdmaReduceOp::Nop);
                emit_cdma_post();
                if (scopy) {
                    emit_single_drain_l2(sub_off(recv_s, t), rcnt, kL2SramBaseAddr);
                } else {
                    emit_gdma_bar();
                    emit_4core_drain_l2(sub_off(recv_s, t), rcnt, kL2SramBaseAddr);
                    if (!is_final_step || t + 1u < n_tiles) {
                        emit_gdma_bar();
                    }
                }
            }
        }
    }
    cmd.emit_all_cores_barrier(next_barrier_msg());
}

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
                                   bool skip_start_barrier) {
    if (n_ranks == 2u) {
        emit_c2c_allreduce_bf16_2chip(cmd, ddr_tag, src_off, dst_off, n_elems,
                                      msg, c2c_seq, skip_start_barrier);
        return;
    }
    if (n_ranks == 4u) {
        const C2cAllReduceAlgo algo = (topo_kind == C2cTopologyKind::QuadCascade)
                                          ? C2cAllReduceAlgo::Cascade
                                          : C2cAllReduceAlgo::Ring;
        emit_c2c_allreduce_4chip(cmd, rank, algo, ddr_tag, src_off, dst_off, n_elems,
                                 msg, c2c_seq, skip_start_barrier);
        return;
    }
    throw std::invalid_argument("emit_c2c_allreduce_bf16_nchip unsupported n_ranks: " +
                                std::to_string(n_ranks));
}

void emit_c2c_broadcast_nchip(MultiCoreCmdBuffer& cmd,
                              size_t n_ranks,
                              uint32_t rank,
                              C2cTopologyKind topo_kind,
                              uint8_t ddr_tag,
                              uint64_t off,
                              uint32_t n_bytes,
                              uint16_t& msg,
                              uint32_t& c2c_seq,
                              bool skip_start_barrier) {
    if (n_bytes == 0u) return;
    if (n_ranks == 2u) {
        emit_c2c_broadcast_2chip(cmd, rank, ddr_tag, off, n_bytes, msg, c2c_seq, skip_start_barrier);
        return;
    }
    if (n_ranks != 4u || rank >= 4u) {
        throw std::invalid_argument("emit_c2c_broadcast_nchip requires n_ranks in {2, 4} and valid rank");
    }
    if ((n_bytes & 1u) != 0u) {
        throw std::invalid_argument("emit_c2c_broadcast_nchip requires even n_bytes");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument("emit_c2c_broadcast_nchip requires 4-core full-chip topology");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument("emit_c2c_broadcast_nchip invalid DDR tag");
    }

    constexpr uint32_t kMaxChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 512 KiB
    constexpr uint32_t kSingleCoreCopyMaxElems = 8192u;                               // 16 KiB
    const uint32_t total_elems = n_bytes / 2u;
    const bool is_cascade = (topo_kind == C2cTopologyKind::QuadCascade);
    const uint16_t gdma_bar[2] = {
        kC2cGdmaBarrierBase,
        static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u),
    };
    uint32_t gdma_bar_parity = 0u;
    auto emit_gdma_bar = [&]() {
        cmd.emit_gdma_only_barrier(gdma_bar[gdma_bar_parity & 1u]);
        ++gdma_bar_parity;
    };
    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    auto emit_bcast_step = [&](uint64_t chunk_off, uint32_t chunk_elems, bool drain_ddr, bool sync_after_drain) {
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 0;
        sd.n_elems = chunk_elems;
        sd.src_addr = make_tagged_addr(ddr_tag, chunk_off);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Nop;
        rd.n_elems = chunk_elems;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);
        ++c2c_seq;

        if (drain_ddr) {
            if (chunk_elems <= kSingleCoreCopyMaxElems) {
                DmaGeneralDesc dg;
                dg.src_data_format = DmaFormat::Bf16;
                dg.src_wsize = chunk_elems;
                dg.src_addr = kL2SramBaseAddr;
                dg.dst_addr = make_tagged_addr(ddr_tag, chunk_off);
                cmd.core(kCoreNum - 1u).emit_dma_general(dg);
            } else {
                emit_gdma_bar();
                const uint32_t q = chunk_elems / kCoreNum;
                const uint32_t rem = chunk_elems % kCoreNum;
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    const uint32_t lc = q + (c < rem ? 1u : 0u);
                    if (lc == 0u) continue;
                    const uint32_t local_elem = c * q + std::min(c, rem);
                    DmaGeneralDesc dg;
                    dg.src_data_format = DmaFormat::Bf16;
                    dg.src_wsize = lc;
                    dg.src_addr = kL2SramBaseAddr + static_cast<uint64_t>(local_elem) * 2ULL;
                    dg.dst_addr = make_tagged_addr(ddr_tag, chunk_off + static_cast<uint64_t>(local_elem) * 2ULL);
                    cmd.core(c).emit_dma_general(dg);
                }
                if (sync_after_drain) emit_gdma_bar();
            }
        }
    };

    for (uint32_t elem_off = 0; elem_off < total_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, total_elems - elem_off);
        const uint64_t chunk_off = off + static_cast<uint64_t>(elem_off) * 2ULL;
        if (is_cascade) {
            // 3-stage adjacent broadcast matching Cascade outer->inner->outer cadence:
            //   Stage 0 (0<->1, 2<->3): Rank 0 -> Rank 1 (Rank 1 drains to DDR)
            //   Stage 1 (1<->2):        Rank 1 -> Rank 2 (Rank 2 drains to DDR; 0 & 3 idle)
            //   Stage 2 (0<->1, 2<->3): Rank 2 -> Rank 3 (Rank 3 drains to DDR)
            emit_bcast_step(chunk_off, chunk_elems, /*drain_ddr=*/(rank == 1u), /*sync_after_drain=*/true);
            if (rank == 1u || rank == 2u) {
                emit_bcast_step(chunk_off, chunk_elems, /*drain_ddr=*/(rank == 2u), /*sync_after_drain=*/true);
            }
            emit_bcast_step(chunk_off, chunk_elems, /*drain_ddr=*/(rank == 3u), /*sync_after_drain=*/false);
        } else {
            // 2-step Switch Butterfly broadcast (identical src_addr across all 4 ranks):
            //   Step 0 (0<->1, 2<->3): Rank 0 -> Rank 1 (Rank 1 drains to DDR)
            //   Step 1 (0<->2, 1<->3): Rank 0 -> Rank 2 & Rank 1 -> Rank 3 (Ranks 2 & 3 drain)
            emit_bcast_step(chunk_off, chunk_elems, /*drain_ddr=*/(rank == 1u), /*sync_after_drain=*/true);
            emit_bcast_step(chunk_off, chunk_elems, /*drain_ddr=*/(rank == 2u || rank == 3u), /*sync_after_drain=*/false);
        }
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }
}

void emit_c2c_allgather_f32_nchip(MultiCoreCmdBuffer& cmd,
                                  size_t n_ranks,
                                  uint32_t rank,
                                  C2cTopologyKind topo_kind,
                                  uint8_t ddr_tag,
                                  uint64_t base_off,
                                  uint32_t shard_elems,
                                  uint16_t& msg,
                                  uint32_t& c2c_seq,
                                  bool skip_start_barrier) {
    if (shard_elems == 0u) return;
    if (n_ranks == 2u) {
        emit_c2c_exchange_halves_f32_2chip(cmd, rank, ddr_tag, base_off, shard_elems,
                                           msg, c2c_seq, skip_start_barrier);
        return;
    }
    if (n_ranks != 4u || rank >= 4u) {
        throw std::invalid_argument("emit_c2c_allgather_f32_nchip requires n_ranks in {2, 4} and valid rank");
    }
    if (cmd.num_cores() != kCoreNum || cmd.core_start() != 0u) {
        throw std::invalid_argument("emit_c2c_allgather_f32_nchip requires 4-core full-chip topology");
    }
    if (ddr_tag < kTagCoeff || ddr_tag > kTagUserEnd) {
        throw std::invalid_argument("emit_c2c_allgather_f32_nchip invalid DDR tag");
    }

    const uint64_t shard_bytes = static_cast<uint64_t>(shard_elems) * sizeof(float);
    if (shard_bytes * 2ULL > kL2SramSizeBytes / 2u) {
        throw std::invalid_argument("emit_c2c_allgather_f32_nchip exceeds single L2 SRAM tile");
    }
    const uint32_t n_u16 = shard_elems * 2u;
    const bool is_cascade = (topo_kind == C2cTopologyKind::QuadCascade);

    auto next_barrier_msg = [&]() -> uint16_t {
        uint16_t m = (msg >= 0x18u && msg < kC2cGdmaBarrierBase) ? msg : uint16_t{0x18u};
        msg = static_cast<uint16_t>(0x18u + ((m - 0x18u + 1u) % (kC2cGdmaBarrierBase - 0x18u)));
        return m;
    };

    if (!skip_start_barrier) {
        cmd.emit_all_cores_barrier(next_barrier_msg());
    }

    auto& cdma = cmd.cdma();
    auto emit_ag_step = [&](uint64_t send_off, uint64_t recv_off, uint32_t step_u16, bool drain_ddr) {
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_pre, 2u);
        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_pre, 2u);
        cdma.emit_tx_wait_msg(ccl_pre, 2u);
        cdma.emit_nop();

        CdmaSendDesc sd;
        sd.intr_en = 1;
        sd.stride_enable = 1;
        sd.nchw_copy = 1;
        sd.src_data_format = DmaFormat::Bf16;
        sd.psum_op = 0;
        sd.n_elems = step_u16;
        sd.src_addr = make_tagged_addr(ddr_tag, send_off);
        cdma.emit_send(sd);

        CdmaRecvDesc rd;
        rd.intr_en = 0;
        rd.stride_enable = 1;
        rd.nchw_copy = 0;
        rd.dst_data_format = DmaFormat::Bf16;
        rd.reduce_op = CdmaReduceOp::Nop;
        rd.n_elems = step_u16;
        rd.dst_addr = kL2SramBaseAddr;
        cdma.emit_recv(rd);

        cdma.emit_nop();
        cdma.emit_tx_send_msg(ccl_post, 2u);
        cdma.emit_tx_wait_msg(ccl_post, 2u);
        cdma.emit_nop();
        cmd.core(kCoreNum - 1u).emit_gdma_msg_sync(ccl_post, 2u);
        ++c2c_seq;

        if (drain_ddr) {
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = step_u16;
            dg.src_addr = kL2SramBaseAddr;
            dg.dst_addr = make_tagged_addr(ddr_tag, recv_off);
            cmd.core(kCoreNum - 1u).emit_dma_general(dg);
        }
    };

    if (is_cascade) {
        // 3-stage Cascade AllGather (strictly adjacent 0<->1, 1<->2, 2<->3):
        //   Stage 0 (0<->1, 2<->3): exchange quarters -> {0,1} hold [Q0,Q1], {2,3} hold [Q2,Q3]
        //   Stage 1 (1<->2):        exchange halves   -> {1,2} hold [Q0,Q1,Q2,Q3]
        //   Stage 2 (0<->1, 2<->3): forward missing halves to {0,3} -> all 4 hold [Q0,Q1,Q2,Q3]
        const uint32_t pair_peer = rank ^ 1u;
        emit_ag_step(base_off + static_cast<uint64_t>(rank) * shard_bytes,
                     base_off + static_cast<uint64_t>(pair_peer) * shard_bytes,
                     n_u16, /*drain_ddr=*/true);
        if (rank == 1u || rank == 2u) {
            const uint64_t my_half = (rank == 1u) ? base_off : (base_off + 2ULL * shard_bytes);
            const uint64_t peer_half = (rank == 1u) ? (base_off + 2ULL * shard_bytes) : base_off;
            emit_ag_step(my_half, peer_half, n_u16 * 2u, /*drain_ddr=*/true);
        }
        if (rank == 0u || rank == 1u) {
            const uint64_t send_h = (rank == 1u) ? (base_off + 2ULL * shard_bytes) : base_off;
            emit_ag_step(send_h, base_off + 2ULL * shard_bytes, n_u16 * 2u, /*drain_ddr=*/(rank == 0u));
        } else {
            const uint64_t send_h = (rank == 2u) ? base_off : (base_off + 2ULL * shard_bytes);
            emit_ag_step(send_h, base_off, n_u16 * 2u, /*drain_ddr=*/(rank == 3u));
        }
    } else {
        // 3-step Switch Ring AllGather (r -> (r+1)%4, distinct src_addr per rank)
        for (uint32_t step = 0; step < 3u; ++step) {
            const uint32_t send_q = (rank + 4u - step) & 3u;
            const uint32_t recv_q = (rank + 3u - step) & 3u;
            emit_ag_step(base_off + static_cast<uint64_t>(send_q) * shard_bytes,
                         base_off + static_cast<uint64_t>(recv_q) * shard_bytes,
                         n_u16, /*drain_ddr=*/true);
        }
    }
    cmd.emit_all_cores_barrier(next_barrier_msg());
}

} // namespace cv84x6
