#include "cv84x6/isa.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace cv84x6 {

void emit_c2c_allreduce_bf16_2chip(MultiCoreCmdBuffer& cmd,
                                   uint8_t ddr_tag,
                                   uint64_t src_off,
                                   uint64_t dst_off,
                                   uint32_t n_elems,
                                   uint16_t& msg,
                                   uint32_t& c2c_seq) {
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
    static_assert(static_cast<uint64_t>(kMaxChunkElems) * 2ULL <= kL2SramSizeBytes,
                  "C2C AllReduce tile exceeds L2 SRAM capacity");

    // Synchronize all 4 cores (BDC + GDMA) before reading DDR partial sums into L2 SRAM.
    cmd.emit_all_cores_barrier(msg++);

    auto& cdma = cmd.cdma();
    for (uint32_t elem_off = 0; elem_off < n_elems; elem_off += kMaxChunkElems) {
        const uint32_t chunk_elems = std::min(kMaxChunkElems, n_elems - elem_off);
        const uint32_t q = chunk_elems / kCoreNum;
        const uint32_t rem = chunk_elems % kCoreNum;

        // 1. Parallel 4-core DDR -> L2 SRAM staging via DMA_general.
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
        const uint16_t gdma_pre = kC2cGdmaBarrierBase;
        const uint16_t gdma_post = static_cast<uint16_t>(kC2cGdmaBarrierBase + 1u);
        const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
        const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);

        cmd.emit_gdma_only_barrier(gdma_pre);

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

        // 6. All 4 GDMAs confirm hardware reduction finished (cnt = 4).
        cmd.emit_gdma_only_barrier(gdma_post);

        // 7. Parallel 4-core L2 SRAM -> DDR write-back via DMA_general.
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

        // 8. Full 8-engine barrier: guarantees L2 SRAM is drained before the next chunk
        //    (when tiling > 512 KiB) and guarantees all cores' BDC+GDMA observe reduced DDR.
        cmd.emit_all_cores_barrier(msg++);
        ++c2c_seq;
    }
}

} // namespace cv84x6
