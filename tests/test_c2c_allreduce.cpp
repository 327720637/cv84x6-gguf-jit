#include "cv84x6/gguf.hpp"
#include "cv84x6/isa.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/runtime.hpp"
#include "backend/multi/tp_c2c_layer.hpp"
#include "../sim/hw_profile.hpp"
#include "isa_emulator.hpp"
#include "isa_verifier.hpp"
#include "static_program.hpp"
#include "test_framework.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace cv84x6;

namespace {

uint64_t load_u64_le(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint32_t load_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// ============================================================================
// Dual-Rank 9-Engine Functional Simulator for GDMA + L2 SRAM + CDMA AllReduce
// ============================================================================
struct DualRankC2cSim {
    struct Chip {
        std::vector<uint8_t> ddr;
        std::vector<uint8_t> l2_sram;
        std::array<std::vector<DecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<DecodedGdma>, kCoreNum> gdma;
        std::vector<DecodedCdma> cdma;
        std::array<size_t, kCoreNum> bdc_pc{};
        std::array<size_t, kCoreNum> gdma_pc{};
        size_t cdma_pc = 0;
        std::array<uint32_t, 512> total_sends{};
        std::array<std::array<uint32_t, 512>, kCoreNum * 2u + 1u> wait_round{};
    };

    std::array<Chip, 2> chips;

    void init(size_t ddr_bytes, const MultiCoreCmdBuffer& cmd) {
        for (size_t r = 0; r < 2u; ++r) {
            chips[r].ddr.assign(ddr_bytes, 0);
            chips[r].l2_sram.assign(kL2SramSizeBytes, 0xCC);
            std::string err;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(decode_bdc_stream(cmd.core(c).bdc_data(), cmd.core(c).bdc_size(),
                                              chips[r].bdc[c], &err));
                ASSERT_TRUE(decode_gdma_stream(cmd.core(c).gdma_data(), cmd.core(c).gdma_size(),
                                               chips[r].gdma[c], &err));
            }
            ASSERT_TRUE(cmd.has_cdma());
            ASSERT_TRUE(decode_cdma_stream(cmd.cdma().data(), cmd.cdma().size(), chips[r].cdma, &err));
            chips[r].bdc_pc.fill(0);
            chips[r].gdma_pc.fill(0);
            chips[r].cdma_pc = 0;
            chips[r].total_sends.fill(0);
            for (auto& wr : chips[r].wait_round) wr.fill(0);
        }
    }

    static uint8_t* resolve_ptr(Chip& chip, uint64_t addr45, size_t n_bytes) {
        const uint8_t tag = extract_tag(addr45);
        if (tag == 0u) {
            ASSERT_TRUE(addr45 >= kL2SramBaseAddr);
            const size_t off = static_cast<size_t>(addr45 - kL2SramBaseAddr);
            ASSERT_TRUE(off + n_bytes <= chip.l2_sram.size());
            return chip.l2_sram.data() + off;
        }
        const size_t off = static_cast<size_t>(extract_offset(addr45));
        ASSERT_TRUE(off + n_bytes <= chip.ddr.size());
        return chip.ddr.data() + off;
    }

    void run() {
        while (true) {
            bool progressed = false;
            bool any_active = false;

            // Step BDC + GDMA + CDMA-sys on each chip independently.
            for (size_t r = 0; r < 2u; ++r) {
                auto& ch = chips[r];
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    if (ch.bdc_pc[c] < ch.bdc[c].size()) {
                        any_active = true;
                        const auto& b = ch.bdc[c][ch.bdc_pc[c]];
                        const uint32_t req_g =
                            (b.kind == BdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                        bool ready = (ch.gdma_pc[c] >= req_g);
                        if (ready && b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                            const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                            const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                            const uint32_t eng = c * 2u;
                            ready = (ch.total_sends[mid] >= (ch.wait_round[eng][mid] + 1u) * cnt);
                            if (ready) ch.wait_round[eng][mid]++;
                        } else if (ready && b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                            const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                            ch.total_sends[mid]++;
                        }
                        if (ready) {
                            ch.bdc_pc[c]++;
                            progressed = true;
                        }
                    }

                    if (ch.gdma_pc[c] < ch.gdma[c].size()) {
                        any_active = true;
                        const auto& g = ch.gdma[c][ch.gdma_pc[c]];
                        const uint32_t req_b =
                            (g.kind == GdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                        bool ready = (ch.bdc_pc[c] >= req_b);
                        if (ready && g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                            const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                            const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                            const uint32_t eng = c * 2u + 1u;
                            ready = (ch.total_sends[mid] >= (ch.wait_round[eng][mid] + 1u) * cnt);
                            if (ready) ch.wait_round[eng][mid]++;
                        } else if (ready && g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                            const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                            ch.total_sends[mid]++;
                        } else if (ready && g.kind == GdmaKind::General) {
                            const auto& d = g.general;
                            ASSERT_TRUE(d.src_data_format == DmaFormat::Bf16);
                            const size_t n_bytes = static_cast<size_t>(d.src_wsize) * sizeof(uint16_t);
                            const uint8_t* src = resolve_ptr(ch, d.src_addr, n_bytes);
                            uint8_t* dst = resolve_ptr(ch, d.dst_addr, n_bytes);
                            std::memcpy(dst, src, n_bytes);
                        }
                        if (ready) {
                            ch.gdma_pc[c]++;
                            progressed = true;
                        }
                    }
                }

                if (ch.cdma_pc < ch.cdma.size()) {
                    any_active = true;
                    const auto& cd = ch.cdma[ch.cdma_pc];
                    if (cd.kind == CdmaKind::Sys) {
                        bool ready = true;
                        if (cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg) {
                            const uint16_t mid = cd.sys.msg_id;
                            const uint32_t cnt = cd.sys.msg_cnt;
                            const uint32_t eng = kCoreNum * 2u;
                            ready = (ch.total_sends[mid] >= (ch.wait_round[eng][mid] + 1u) * cnt);
                            if (ready) ch.wait_round[eng][mid]++;
                        } else if (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) {
                            ch.total_sends[cd.sys.msg_id]++;
                        }
                        if (ready) {
                            ch.cdma_pc++;
                            progressed = true;
                        }
                    }
                }
            }

            // Paired cross-chip CDMA_send + CDMA_receive rendezvous!
            if (chips[0].cdma_pc + 1u < chips[0].cdma.size() &&
                chips[1].cdma_pc + 1u < chips[1].cdma.size() &&
                chips[0].cdma[chips[0].cdma_pc].kind == CdmaKind::Send &&
                chips[0].cdma[chips[0].cdma_pc + 1u].kind == CdmaKind::Recv &&
                chips[1].cdma[chips[1].cdma_pc].kind == CdmaKind::Send &&
                chips[1].cdma[chips[1].cdma_pc + 1u].kind == CdmaKind::Recv) {
                const auto& s0 = chips[0].cdma[chips[0].cdma_pc].send;
                const auto& r0 = chips[0].cdma[chips[0].cdma_pc + 1u].recv;
                const auto& s1 = chips[1].cdma[chips[1].cdma_pc].send;
                const auto& r1 = chips[1].cdma[chips[1].cdma_pc + 1u].recv;

                ASSERT_EQ(s0.n_elems, r1.n_elems);
                ASSERT_EQ(s1.n_elems, r0.n_elems);
                ASSERT_TRUE(s0.src_data_format == DmaFormat::Bf16);
                ASSERT_TRUE(r0.dst_data_format == DmaFormat::Bf16);
                ASSERT_TRUE(r0.reduce_op == CdmaReduceOp::Add);
                ASSERT_TRUE(r1.reduce_op == CdmaReduceOp::Add);

                const size_t n = s0.n_elems;
                const size_t nb = n * sizeof(uint16_t);
                // Snapshot sent DDR buffers before reducing into peer L2 SRAM
                std::vector<uint16_t> tx0(n), tx1(n);
                std::memcpy(tx0.data(), resolve_ptr(chips[0], s0.src_addr, nb), nb);
                std::memcpy(tx1.data(), resolve_ptr(chips[1], s1.src_addr, nb), nb);

                auto* l2_0 = reinterpret_cast<uint16_t*>(resolve_ptr(chips[0], r0.dst_addr, nb));
                auto* l2_1 = reinterpret_cast<uint16_t*>(resolve_ptr(chips[1], r1.dst_addr, nb));
                for (size_t i = 0; i < n; ++i) {
                    l2_0[i] = f32_to_bf16(bf16_to_f32(l2_0[i]) + bf16_to_f32(tx1[i]));
                    l2_1[i] = f32_to_bf16(bf16_to_f32(l2_1[i]) + bf16_to_f32(tx0[i]));
                }
                chips[0].cdma_pc += 2u;
                chips[1].cdma_pc += 2u;
                progressed = true;
            }

            if (!any_active) break;
            ASSERT_TRUE(progressed);
        }
    }
};

} // namespace

// ============================================================================
// 1. Bit-Exact Hardware Descriptor Golden Checks (vs real CV84X6 bmodel bytes)
// ============================================================================
TEST_CASE(c2c_descriptors_bit_exact_golden) {
    // CDMA_send golden: n_elems=0xa00, tag=2 + 0x10_0000_3000 (h13=0x210, l32=0x3000), BF16, psum=1
    CdmaSendDesc sd;
    sd.intr_en = 1;
    sd.stride_enable = 1;
    sd.nchw_copy = 1;
    sd.src_data_format = DmaFormat::Bf16;
    sd.psum_op = 1;
    sd.n_elems = 0xa00u;
    sd.src_addr = 0x0000021000003000ULL;
    auto sb = sd.encode();
    ASSERT_EQ(load_u64_le(sb.data() + 0),  0x00000a0022105007ULL);
    ASSERT_EQ(load_u64_le(sb.data() + 8),  0x00000a0000000a00ULL);
    ASSERT_EQ(load_u64_le(sb.data() + 16), 0x0000000100010001ULL);
    ASSERT_EQ(load_u64_le(sb.data() + 24), 0x0000300000000a00ULL);
    ASSERT_EQ(load_u64_le(sb.data() + 32), 0ULL);
    ASSERT_EQ(load_u64_le(sb.data() + 40), 0ULL);

    // CDMA_receive golden: n_elems=0xa00, dst=0x26d20000 (L2 SRAM), BF16 @ bits[14..11], ADD (4<<29)
    CdmaRecvDesc rd;
    rd.intr_en = 0;
    rd.stride_enable = 1;
    rd.nchw_copy = 0;
    rd.dst_data_format = DmaFormat::Bf16;
    rd.reduce_op = CdmaReduceOp::Add;
    rd.n_elems = 0xa00u;
    rd.dst_addr = kL2SramBaseAddr;
    auto rb = rd.encode();
    ASSERT_EQ(load_u64_le(rb.data() + 0),  0x00000a0080002842ULL);
    ASSERT_EQ(load_u64_le(rb.data() + 8),  0x00000a0000000a00ULL);
    ASSERT_EQ(load_u64_le(rb.data() + 16), 0x0000000100010001ULL);
    ASSERT_EQ(load_u64_le(rb.data() + 24), 0x26d2000000000a00ULL);
    ASSERT_EQ(load_u64_le(rb.data() + 32), 0ULL);
    ASSERT_EQ(load_u64_le(rb.data() + 40), 0ULL);

    // sCDMA_sys golden words
    auto snop = CdmaSysDesc::nop().encode();
    ASSERT_EQ(load_u64_le(snop.data() + 0), 0x0000000000000170ULL);
    ASSERT_EQ(load_u64_le(snop.data() + 8), 0ULL);

    auto ssend = CdmaSysDesc::tx_send_msg(0x28u, 2u).encode();
    ASSERT_EQ(load_u64_le(ssend.data() + 0), 0x0000022800000370ULL);
    ASSERT_EQ(load_u64_le(ssend.data() + 8), 0ULL);

    auto swait = CdmaSysDesc::tx_wait_msg(0x28u, 2u).encode();
    ASSERT_EQ(load_u64_le(swait.data() + 0), 0x0000022800000470ULL);
    ASSERT_EQ(load_u64_le(swait.data() + 8), 0ULL);

    auto send_end = CdmaSysDesc::chain_end().encode();
    ASSERT_EQ(load_u64_le(send_end.data() + 0), 0x0000000000000078ULL);
    ASSERT_EQ(load_u64_le(send_end.data() + 8), 0ULL);

    // DMA_general golden: DDR -> L2 SRAM, BF16, 0x280 elems, dep=0x1000e7
    DmaGeneralDesc dg;
    dg.src_data_format = DmaFormat::Bf16;
    dg.cmd_id_dep = make_op_dep(0xe7u);
    dg.src_wsize = 0x280u;
    dg.src_addr = 0x0000021000000f00ULL;
    dg.dst_addr = 0x0000000026d20f00ULL;
    auto gb = dg.encode();
    ASSERT_EQ(load_u64_le(gb.data() + 0),  0x00000a0300000002ULL);
    ASSERT_EQ(load_u64_le(gb.data() + 8),  0x00000000001000e7ULL);
    ASSERT_EQ(load_u64_le(gb.data() + 48), 0x0280000100010001ULL);
    ASSERT_EQ(load_u64_le(gb.data() + 56), 0x0000000000000000ULL);
    ASSERT_EQ(load_u64_le(gb.data() + 64), 0x0000021000000f00ULL);
    ASSERT_EQ(load_u64_le(gb.data() + 72), 0x0000000026d20f00ULL);
    ASSERT_EQ(load_u64_le(gb.data() + 88), 0xFFFFFFFFFFFFFFFFULL);

    // Verify > 65535 element count splits cleanly across w_lo (@432) and w_hi (@496)
    DmaGeneralDesc dg_big;
    dg_big.src_wsize = 0x00031234u;
    auto gbb = dg_big.encode();
    ASSERT_EQ(load_u64_le(gbb.data() + 48), 0x1234000100010001ULL);
    ASSERT_EQ(load_u64_le(gbb.data() + 56), 0x0003000000000000ULL);
}

// ============================================================================
// 2. sg_api_multi_fullnet 60B Legacy vs 76B SCCL+CDMA Wire Framing + Patching
// ============================================================================
TEST_CASE(c2c_multi_fullnet_wire_framing) {
    MultiFullnetRequest base;
    base.num_cores = 4;
    base.inputs.push_back({0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0});
    base.inputs.push_back({0x200000000ULL, make_tagged_addr(kTagLayerWeights, 0), 0});
    base.outputs.push_back({0x300000000ULL, make_tagged_addr(kTagLogitsOut, 0), 0});
    for (uint32_t c = 0; c < 4u; ++c) {
        base.bdc_cmd_addrs[c] = 0x400000000ULL + c * 0x2000ULL;
        base.gdma_cmd_addrs[c] = 0x400001000ULL + c * 0x2000ULL;
        base.cmd_groups[c].push_back({10, 12, 512, 1024});
    }

    auto legacy = build_multi_fullnet_payload(base);
    ASSERT_EQ(legacy.size() % 4u, 0u);
    const size_t legacy_per_core = legacy.size() / 4u;

    MultiFullnetRequest sccl = base;
    sccl.sccl = ScclInitInfo{2u, 1u, 0u, 0u};
    sccl.cdma_cmd_addrs = {0x500000000ULL, 0ULL};
    sccl.cdma_cmd_nums = {33u, 0u};
    auto wired = build_multi_fullnet_payload(sccl);
    ASSERT_EQ(wired.size() % 4u, 0u);
    const size_t sccl_per_core = wired.size() / 4u;
    // Exact +16B per core for the 4x u32 SCCL header!
    ASSERT_EQ(sccl_per_core, legacy_per_core + 16u);

    // Check every core's trailing 44B (16B SCCL + 28B CDMA):
    //   - Cores 0..2 carry SCCL header + cdma_port_num = 0
    //   - Core 3 carries SCCL header + cdma_port_num = 1 + desc[0]={33, 0x500000000}
    for (uint32_t c = 0; c < 4u; ++c) {
        const uint8_t* tail = wired.data() + (c + 1u) * sccl_per_core - 44u;
        ASSERT_EQ(load_u32_le(tail + 0), 2u);  // chip_num
        ASSERT_EQ(load_u32_le(tail + 4), 1u);  // rank
        ASSERT_EQ(load_u32_le(tail + 8), 0u);  // sccl_algo
        ASSERT_EQ(load_u32_le(tail + 12), 0u); // chip_map_start
        const uint32_t port_num = load_u32_le(tail + 16);
        const uint32_t desc0_num = load_u32_le(tail + 20);
        const uint64_t desc0_addr = load_u64_le(tail + 24);
        const uint32_t desc1_num = load_u32_le(tail + 32);
        const uint64_t desc1_addr = load_u64_le(tail + 36);
        if (c == 3u) {
            ASSERT_EQ(port_num, 1u);
            ASSERT_EQ(desc0_num, 33u);
            ASSERT_EQ(desc0_addr, 0x500000000ULL);
            ASSERT_EQ(desc1_num, 0u);
            ASSERT_EQ(desc1_addr, 0ULL);
        } else {
            ASSERT_EQ(port_num, 0u);
            ASSERT_EQ(desc0_num, 0u);
            ASSERT_EQ(desc0_addr, 0ULL);
            ASSERT_EQ(desc1_num, 0u);
            ASSERT_EQ(desc1_addr, 0ULL);
        }
    }

    // Verify PreparedLaunch::patch_input_addr works cleanly with SCCL+CDMA enabled!
    PreparedLaunch pl;
    pl.num_cores = sccl.num_cores;
    pl.fullnet_payload = wired;
    pl.fullnet_per_core_sz = sccl_per_core;
    ASSERT_TRUE(pl.patch_input_addr(1, 0x777700000ULL));
    for (uint32_t c = 0; c < 4u; ++c) {
        const uint8_t* slot = pl.fullnet_payload.data() + c * sccl_per_core + 4u + 20u;
        ASSERT_EQ(load_u64_le(slot), 0x777700000ULL);
    }

    // Negative validation: CDMA without SCCL, unaligned CDMA addr, out-of-range rank
    {
        MultiFullnetRequest bad = base;
        bad.cdma_cmd_addrs = {0x500000000ULL, 0ULL};
        bad.cdma_cmd_nums = {10u, 0u};
        bool threw = false;
        try { (void)build_multi_fullnet_payload(bad); } catch (const std::invalid_argument&) { threw = true; }
        ASSERT_TRUE(threw);
    }
    {
        MultiFullnetRequest bad = sccl;
        bad.cdma_cmd_addrs[0] = 0x500000040ULL; // not 128B aligned
        bool threw = false;
        try { (void)build_multi_fullnet_payload(bad); } catch (const std::invalid_argument&) { threw = true; }
        ASSERT_TRUE(threw);
    }
    {
        MultiFullnetRequest bad = sccl;
        bad.sccl.rank = 2u; // >= chip_num
        bool threw = false;
        try { (void)build_multi_fullnet_payload(bad); } catch (const std::invalid_argument&) { threw = true; }
        ASSERT_TRUE(threw);
    }
}

// ============================================================================
// 3. Dual-Rank Functional Simulation: Bit-Exact BF16 AllReduce (Decode + Multi-Chunk Prefill)
// ============================================================================
TEST_CASE(c2c_allreduce_dual_rank_functional_sim) {
    const std::vector<uint32_t> test_sizes = {1u, 3u, 7u, 2560u, 5120u, 40960u, 300000u};
    for (uint32_t n_elems : test_sizes) {
        MultiCoreCmdBuffer cmd(4, 0);
        uint16_t msg = 0x18;
        uint32_t c2c_seq = 0;
        const uint64_t src_off = 4096ULL;
        const uint64_t dst_off = 4096ULL; // in-place (matches TP proj_tmp/hidden)
        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, src_off, dst_off, n_elems, msg, c2c_seq);
        // Second consecutive AllReduce to exercise alternating msg_id pairs (0x2C/0x2D <-> 0x2E/0x2F)
        const uint64_t dst2_off = align_up_sz(src_off + static_cast<uint64_t>(n_elems) * 2ULL + 4096ULL, 4096ULL);
        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, src_off, dst2_off, n_elems, msg, c2c_seq);
        cmd.finalize();

        // Static ISA Verifier (9-engine deadlock freedom + L2 SRAM bounds + alignment)
        std::vector<TensorBinding> binds = {{0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0}};
        VerifyOptions vopts;
        vopts.strict_bindings = true;
        VerifyReport rep = verify_cmd_buffer(cmd, binds, vopts);
        ASSERT_TRUE(rep.ok);
        ASSERT_TRUE(rep.total_cdma_cmds > 0u);

        // StaticProgramLayout verifies CDMA page-aligned placement & byte copy
        detail::StaticProgramLayout layout(cmd);
        ASSERT_EQ(layout.request.cdma_cmd_nums[0], cmd.cdma().cmd_count());
        ASSERT_EQ(layout.request.cdma_cmd_addrs[0] % 4096u, 0u);
        std::vector<uint8_t> ion_img(layout.bytes, 0);
        layout.copy_to(cmd, ion_img.data());
        ASSERT_EQ(std::memcmp(ion_img.data() + layout.request.cdma_cmd_addrs[0],
                              cmd.cdma().data(), cmd.cdma().size()), 0);

        // Dual-Rank Simulation
        const size_t ddr_sz = static_cast<size_t>(dst2_off) + static_cast<size_t>(n_elems) * 2u + 4096u;
        DualRankC2cSim sim;
        sim.init(ddr_sz, cmd);

        std::vector<uint16_t> a0(n_elems), a1(n_elems);
        for (uint32_t i = 0; i < n_elems; ++i) {
            const float v0 = static_cast<float>((static_cast<int>(i % 97u) - 48)) * 0.125f;
            const float v1 = static_cast<float>((static_cast<int>((i * 7u) % 89u) - 44)) * 0.0625f;
            a0[i] = f32_to_bf16(v0);
            a1[i] = f32_to_bf16(v1);
        }
        std::memcpy(sim.chips[0].ddr.data() + src_off, a0.data(), n_elems * sizeof(uint16_t));
        std::memcpy(sim.chips[1].ddr.data() + src_off, a1.data(), n_elems * sizeof(uint16_t));

        sim.run();

        // After 1st AllReduce (in-place at src_off): both ranks hold s1 = bf16(a0 + a1)
        // After 2nd AllReduce (src_off -> dst2_off): both ranks hold s2 = bf16(s1 + s1)
        const auto* out0_1 = reinterpret_cast<const uint16_t*>(sim.chips[0].ddr.data() + src_off);
        const auto* out1_1 = reinterpret_cast<const uint16_t*>(sim.chips[1].ddr.data() + src_off);
        const auto* out0_2 = reinterpret_cast<const uint16_t*>(sim.chips[0].ddr.data() + dst2_off);
        const auto* out1_2 = reinterpret_cast<const uint16_t*>(sim.chips[1].ddr.data() + dst2_off);
        for (uint32_t i = 0; i < n_elems; ++i) {
            const uint16_t exp1 = f32_to_bf16(bf16_to_f32(a0[i]) + bf16_to_f32(a1[i]));
            const uint16_t exp2 = f32_to_bf16(bf16_to_f32(exp1) + bf16_to_f32(exp1));
            ASSERT_EQ(out0_1[i], exp1);
            ASSERT_EQ(out1_1[i], exp1);
            ASSERT_EQ(out0_2[i], exp2);
            ASSERT_EQ(out1_2[i], exp2);
        }
    }
}

// ============================================================================
// 4. Multi-Layer Fused Dense TP=2 + OutputHead Single-Launch Verifier Audit
// ============================================================================
TEST_CASE(c2c_fused_multilayer_dense_and_head_verify) {
    constexpr uint32_t kM = 1;
    constexpr uint32_t kH = 256;
    constexpr uint32_t kFfn = 512;
    constexpr uint32_t kHeads = 4;
    constexpr uint32_t kKvHeads = 2;
    constexpr uint32_t kHeadDim = 64;
    constexpr uint32_t kKvBucket = 64;
    constexpr uint32_t kVocabRank = 1024;

    NeuronLayout nl = plan_neuron_layout(kM, kH, kFfn, kHeads, kKvHeads, kHeadDim);
    RopeMaskLayout rl = plan_rope_mask_layout(kM, kHeadDim, kKvBucket);

    MultiCoreCmdBuffer cmd(4, 0);
    uint16_t msg = 0x18;
    uint32_t c2c_seq = 0;

    // Fuse 4 layers (Full-TP: 2 C2C AllReduces per layer = 8 C2C AllReduces) + OutputHead into 1 launch!
    for (uint32_t layer = 0; layer < 4u; ++layer) {
        TransformerLayerConfig cfg;
        cfg.M = kM;
        cfg.kv_bucket = kKvBucket;
        cfg.max_seq = 256;
        cfg.hidden_size = kH;
        cfg.ffn_size = kFfn;
        cfg.n_heads = kHeads;
        cfg.n_kv_heads = kKvHeads;
        cfg.head_dim = kHeadDim;
        cfg.rotary_dim = kHeadDim;
        cfg.neuron = nl;
        cfg.rope_mask = rl;
        cfg.skip_start_barrier = (layer > 0u);
        cfg.fuse_input_res_norm = (layer > 0u);
        cfg.skip_post_attn_res_norm = true;
        emit_transformer_attn_and_resnorm_4core(cmd, cfg, msg);

        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, kM * kH, msg, c2c_seq);

        TransformerLayerConfig fcfg = cfg;
        fcfg.skip_start_barrier = true;
        fcfg.ffn_starts_with_res_norm = true;
        fcfg.skip_end_residual = true;
        emit_transformer_ffn_4core(cmd, fcfg, msg);

        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, kM * kH, msg, c2c_seq);
    }

    OutputHeadConfig hc;
    hc.M = kM;
    hc.hidden_size = kH;
    hc.vocab_size = kVocabRank;
    hc.lm_head_bits = 4;
    hc.group_size = 32;
    hc.tag_input = kTagActNeuron;
    hc.offset_input = nl.hidden;
    hc.tag_norm_tmp = kTagActNeuron;
    hc.offset_norm_tmp = nl.norm;
    hc.skip_start_barrier = true;
    hc.fuse_input_res_norm = true;
    hc.offset_res_b = nl.proj_tmp;
    hc.tag_head_weights = kTagLayerWeights;
    hc.tag_logits = kTagLogitsOut;
    emit_output_head_4core(cmd, hc, msg);
    cmd.finalize();

    MultiFullnetRequest req;
    req.num_cores = 4;
    req.sccl = ScclInitInfo{2u, 0u, 0u, 0u};
    req.inputs.push_back({0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({0x200000000ULL, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({0x300000000ULL, make_tagged_addr(kTagRopeMask, 0), 0});
    req.inputs.push_back({0x400000000ULL, make_tagged_addr(kTagKvKRead, 0), 0});
    req.inputs.push_back({0x400000000ULL, make_tagged_addr(kTagKvVRead, 0), 0});
    req.inputs.push_back({0x400000000ULL, make_tagged_addr(kTagKvKWrite, 0), 0});
    req.inputs.push_back({0x400000000ULL, make_tagged_addr(kTagKvVWrite, 0), 0});
    req.outputs.push_back({0x500000000ULL, make_tagged_addr(kTagLogitsOut, 0), 0});
    for (uint32_t c = 0; c < 4u; ++c) {
        req.bdc_cmd_addrs[c] = 0x600000000ULL + c * 0x100000ULL;
        req.gdma_cmd_addrs[c] = 0x600080000ULL + c * 0x100000ULL;
        req.cmd_groups[c].push_back({
            static_cast<int32_t>(cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(cmd.core(c).bdc_size()),
            static_cast<uint32_t>(cmd.core(c).gdma_size()),
        });
    }
    req.cdma_cmd_addrs[0] = 0x700000000ULL;
    req.cdma_cmd_nums[0] = cmd.cdma().cmd_count();

    VerifyOptions vopts;
    vopts.strict_bindings = true;
    VerifyReport rep = verify_multi_fullnet(cmd, req, vopts);
    ASSERT_TRUE(rep.ok);
    ASSERT_EQ(c2c_seq, 8u);
    // 8 AllReduces * 10 CDMA cmds/AR + 1 chain_end = 81 CDMA cmds
    ASSERT_EQ(rep.total_cdma_cmds, 81u);
}

// ============================================================================
// 4b. Multi-Domain 4-Norm + NoPE + Separate Attn Gate + Deferred FFN Post-Norm
// ============================================================================
TEST_CASE(c2c_4norm_nope_multidomain_fused_graph_verifies) {
    MultiCoreCmdBuffer cmd(4, 0);
    uint16_t msg = 0x18;
    uint32_t c2c_seq = 0;

    const uint32_t M = 1;
    const uint32_t hidden = 256;
    const uint32_t ffn = 512;
    const uint32_t kv_bucket = 64;
    const NeuronLayout nl = plan_neuron_layout(M, hidden, ffn, 8, 1, 32,
                                               /*attn_gate=*/true, 0, 0, 0,
                                               /*alloc_gate_up=*/false,
                                               /*sep_attn_gate=*/true);
    const RopeMaskLayout rl0 = plan_rope_mask_layout(M, 32, kv_bucket);
    RopeMaskLayout rl1 = plan_rope_mask_layout(M, 32, kv_bucket);
    rl1.cos_off += 4096;
    rl1.sin_off += 4096;
    rl1.mask_off += 4096;

    // Optional unweighted embd_norm before layer 0
    {
        RmsNormConfig en;
        en.M = M;
        en.hidden = hidden;
        en.eps = 1e-5f;
        en.has_weight = false;
        en.tag_input = kTagActNeuron;
        en.tag_output = kTagActNeuron;
        en.offset_input = nl.hidden;
        en.offset_output = nl.hidden;
        en.emit_end_barrier = true;
        en.barrier_msg_id = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        emit_rmsnorm_4core(cmd, en);
    }

    for (uint32_t layer = 0; layer < 2u; ++layer) {
        const bool is_nope = (layer == 1u);
        TransformerLayerConfig tc;
        tc.M = M;
        tc.kv_bucket = kv_bucket;
        tc.max_seq = 256;
        tc.hidden_size = hidden;
        tc.ffn_size = ffn;
        tc.n_heads = 8;
        tc.n_kv_heads = 1;
        tc.head_dim = 32;
        tc.rotary_dim = 32;
        tc.has_rope = !is_nope;
        tc.has_qk_norm = true;
        tc.attn_output_gate = true;
        tc.attn_output_gate_separate = true;
        tc.has_attn_post_norm = true;
        tc.attn_post_norm_eps = 1e-8f;
        tc.has_ffn_post_norm = true;
        tc.ffn_post_norm_eps = 1e-8f;
        tc.fa_tag_kv_k_read = is_nope ? 6u : 5u;
        tc.fa_tag_kv_v_read = is_nope ? 6u : 5u;
        tc.fa_tag_kv_k_write = is_nope ? 8u : 7u;
        tc.fa_tag_kv_v_write = is_nope ? 8u : 7u;
        for (uint32_t s = 0; s < GqaAttentionConfig::kMaxTagStreams; ++s) {
            tc.fa_kv_read_tags[s] = is_nope ? 6u : 5u;
            tc.fa_kv_write_tags[s] = is_nope ? 8u : 7u;
        }
        tc.neuron = nl;
        tc.rope_mask = is_nope ? rl1 : rl0;
        tc.skip_start_barrier = true;
        tc.fuse_input_res_norm = (layer > 0u);

        TransformerLayerConfig acfg = tc;
        acfg.skip_post_attn_res_norm = true;
        emit_transformer_attn_and_resnorm_4core(cmd, acfg, msg);
        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, M * hidden, msg, c2c_seq);

        TransformerLayerConfig fcfg = tc;
        fcfg.skip_start_barrier = true;
        fcfg.ffn_starts_with_res_norm = true;
        fcfg.skip_end_residual = true;
        fcfg.defer_ffn_post_norm = true;
        emit_transformer_ffn_4core(cmd, fcfg, msg);
        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, M * hidden, msg, c2c_seq);

        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = hidden;
        rn.eps = 1e-8f;
        rn.tag_input = kTagActNeuron;
        rn.offset_input = nl.proj_tmp;
        rn.tag_weight = kTagLayerWeights;
        rn.offset_weight = tc.weights.ffn_post_norm_w;
        rn.tag_output = kTagActNeuron;
        rn.offset_output = nl.proj_tmp;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        emit_rmsnorm_4core(cmd, rn);
    }

    OutputHeadConfig hc;
    hc.M = M;
    hc.hidden_size = hidden;
    hc.vocab_size = 256;
    hc.lm_head_bits = 4;
    hc.group_size = 32;
    hc.tag_input = kTagActNeuron;
    hc.offset_input = nl.hidden;
    hc.tag_norm_tmp = kTagActNeuron;
    hc.offset_norm_tmp = nl.norm;
    hc.skip_start_barrier = true;
    hc.fuse_input_res_norm = true;
    hc.offset_res_b = nl.proj_tmp;
    hc.tag_head_weights = kTagLayerWeights;
    hc.tag_logits = kTagLogitsOut;
    hc.logit_scale = 0.2f;
    hc.logit_softcap = 20.0f;
    emit_output_head_4core(cmd, hc, msg);
    cmd.finalize();

    MultiFullnetRequest req;
    req.num_cores = 4;
    req.sccl = ScclInitInfo{2u, 0u, 0u, 0u};
    req.inputs.push_back({0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0});
    req.inputs.push_back({0x200000000ULL, make_tagged_addr(kTagLayerWeights, 0), 0});
    req.inputs.push_back({0x300000000ULL, make_tagged_addr(kTagRopeMask, 0), 0});
    req.inputs.push_back({0x400000000ULL, make_tagged_addr(5u, 0), 0});
    req.inputs.push_back({0x410000000ULL, make_tagged_addr(6u, 0), 0});
    req.inputs.push_back({0x420000000ULL, make_tagged_addr(7u, 0), 0});
    req.inputs.push_back({0x430000000ULL, make_tagged_addr(8u, 0), 0});
    req.outputs.push_back({0x500000000ULL, make_tagged_addr(kTagLogitsOut, 0), 0});
    for (uint32_t c = 0; c < 4u; ++c) {
        req.bdc_cmd_addrs[c] = 0x600000000ULL + c * 0x100000ULL;
        req.gdma_cmd_addrs[c] = 0x600080000ULL + c * 0x100000ULL;
        req.cmd_groups[c].push_back({
            static_cast<int32_t>(cmd.core(c).bdc_cmd_count()),
            static_cast<int32_t>(cmd.core(c).gdma_cmd_count()),
            static_cast<uint32_t>(cmd.core(c).bdc_size()),
            static_cast<uint32_t>(cmd.core(c).gdma_size()),
        });
    }
    req.cdma_cmd_addrs[0] = 0x700000000ULL;
    req.cdma_cmd_nums[0] = cmd.cdma().cmd_count();

    VerifyOptions vopts;
    vopts.strict_bindings = true;
    VerifyReport rep = verify_multi_fullnet(cmd, req, vopts);
    ASSERT_TRUE(rep.ok);
    ASSERT_EQ(c2c_seq, 4u);
    ASSERT_EQ(rep.total_cdma_cmds, 41u);

    // Also verify C2C=0 deferred prev_ffn_post_norm path on OutputHead
    OutputHeadConfig hc0 = hc;
    hc0.skip_start_barrier = false;
    hc0.has_prev_ffn_post_norm = true;
    hc0.prev_ffn_post_norm_eps = 1e-8f;
    hc0.offset_prev_ffn_post_norm_w = 0;
    MultiCoreCmdBuffer hcmd = jit_output_head_4core(hc0, 4, 0);
    ASSERT_TRUE(hcmd.core(0).bdc_cmd_count() > 0u);
}

// ============================================================================
// 5. Env Parsing & Negative Guards
// ============================================================================
TEST_CASE(c2c_env_and_negative_guards) {
    ASSERT_TRUE(parse_c2c_allreduce_mode("") == C2cAllReduceMode::Auto);
    ASSERT_TRUE(parse_c2c_allreduce_mode("auto") == C2cAllReduceMode::Auto);
    ASSERT_TRUE(parse_c2c_allreduce_mode("1") == C2cAllReduceMode::ForceOn);
    ASSERT_TRUE(parse_c2c_allreduce_mode("ON") == C2cAllReduceMode::ForceOn);
    ASSERT_TRUE(parse_c2c_allreduce_mode("0") == C2cAllReduceMode::ForceOff);
    ASSERT_TRUE(parse_c2c_allreduce_mode("off") == C2cAllReduceMode::ForceOff);

    bool threw_mode = false;
    try { (void)parse_c2c_allreduce_mode("bogus"); } catch (const std::invalid_argument&) { threw_mode = true; }
    ASSERT_TRUE(threw_mode);

    // Reject 2-core topology for C2C AllReduce
    MultiCoreCmdBuffer cmd2(2, 0);
    uint16_t msg = 0x18;
    uint32_t seq = 0;
    bool threw_topo = false;
    try {
        emit_c2c_allreduce_bf16_2chip(cmd2, kTagActNeuron, 0, 0, 256, msg, seq);
    } catch (const std::invalid_argument&) {
        threw_topo = true;
    }
    ASSERT_TRUE(threw_topo);

    // Reject LMEM tag for C2C AllReduce
    MultiCoreCmdBuffer cmd4(4, 0);
    bool threw_tag = false;
    try {
        emit_c2c_allreduce_bf16_2chip(cmd4, kTagLocalMem, 0, 0, 256, msg, seq);
    } catch (const std::invalid_argument&) {
        threw_tag = true;
    }
    ASSERT_TRUE(threw_tag);
}

// ============================================================================
// 6. 64-Layer Deep Multi-Stream C2C Prefill G2 Static Audit (Chunked)
// ============================================================================
TEST_CASE(c2c_prefill_64layer_multistream_g2_audit) {
    // 64-layer hybrid topology (48x GDN + 16x FA, 3:1 pattern), H=5120, TP=2 per-rank dims:
    // n_heads=12 (full 24), n_kv=2 (full 4), head_dim=256, rotary_dim=64,
    // gdn_k=8 (full 16), gdn_v=24 (full 48), gdn_hd=128, ffn=8704 (full 17408).
    constexpr uint32_t kLayers = 64u;
    constexpr uint32_t kH = 5120u;
    constexpr uint32_t kFfn = 8704u;
    constexpr uint32_t kHeads = 12u;
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 256u;
    constexpr uint32_t kRotaryDim = 64u;
    constexpr uint32_t kGdnK = 8u;
    constexpr uint32_t kGdnV = 24u;
    constexpr uint32_t kGdnHd = 128u;
    constexpr uint32_t kKvBucket = 256u;
    constexpr uint32_t kStreams = 8u;
    static constexpr uint8_t kMultiKvReadTags[8]  = {17, 18, 19, 20, 21, 22, 23, 24};
    static constexpr uint8_t kMultiKvWriteTags[8] = {25, 26, 27, 28, 29, 5, 6, 7};

    auto run_64l_chunked_audit = [&](uint32_t M, int env_chunk_layers, uint32_t wbits_main,
                                     size_t expect_min_segs) {
        const NeuronLayout nl = plan_neuron_layout(M, kH, kFfn, kHeads, kKvHeads, kHeadDim,
                                                   /*attn_output_gate=*/true,
                                                   kGdnK, kGdnV, kGdnHd,
                                                   /*allocate_gate_up=*/false,
                                                   /*separate_attn_gate=*/false);
        const RopeMaskLayout rl = plan_rope_mask_layout(M, kRotaryDim, kKvBucket);
        const C2cPrefillChunkPolicy policy =
            resolve_c2c_prefill_chunk_policy(M, kLayers, env_chunk_layers);
        ASSERT_TRUE(policy.enabled);

        std::vector<TensorBinding> binds;
        binds.push_back({0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0});
        binds.push_back({0x200000000ULL, make_tagged_addr(kTagLayerWeights, 0), 0});
        binds.push_back({0x300000000ULL, make_tagged_addr(kTagRopeMask, 0), 0});
        binds.push_back({0x310000000ULL, make_tagged_addr(kTagGdnConvState, 0), 0});
        binds.push_back({0x320000000ULL, make_tagged_addr(kTagGdnRecState, 0), 0});
        binds.push_back({0x330000000ULL, make_tagged_addr(16u, 0), 0});
        for (uint32_t s = 0; s < kStreams; ++s) {
            binds.push_back({0x400000000ULL + s * 0x1000000ULL, make_tagged_addr(kMultiKvReadTags[s], 0), 0});
            binds.push_back({0x500000000ULL + s * 0x1000000ULL, make_tagged_addr(kMultiKvWriteTags[s], 0), 0});
        }

        VerifyOptions vopts;
        vopts.strict_bindings = true;

        MultiCoreCmdBuffer cmd(4, 0);
        uint16_t msg = 0x18;
        uint32_t c2c_seq = 0;
        uint32_t seg_layers = 0;
        size_t n_segs = 0;
        const uint32_t ar_elems = M * kH;

        auto verify_and_flush = [&]() {
            cmd.finalize();
            VerifyReport rep = verify_cmd_buffer(cmd, binds, vopts);
            ASSERT_TRUE(rep.ok);
            ASSERT_EQ(rep.errors.size(), 0u);
            // Every segment must stay strictly below half the 20-bit hardware cmd_id ceiling.
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(cmd.core(c).bdc_cmd_count() < 500000u);
                ASSERT_TRUE(cmd.core(c).gdma_cmd_count() < 200000u);
            }
            ASSERT_TRUE(cmd.cdma().cmd_count() > 0u);
            ASSERT_TRUE(cmd.cdma().cmd_count() <= 5000u);
            detail::StaticProgramLayout layout(cmd);
            ASSERT_EQ(layout.request.cdma_cmd_nums[0], cmd.cdma().cmd_count());
            ++n_segs;
            cmd = MultiCoreCmdBuffer(4, 0);
            msg = 0x18;
            c2c_seq = 0;
            seg_layers = 0;
        };

        for (uint32_t i = 0; i < kLayers; ++i) {
            const bool is_gdn = ((i % 4u) != 3u);
            TransformerLayerConfig tcfg;
            tcfg.M = M;
            tcfg.kv_bucket = kKvBucket;
            tcfg.max_seq = 2048u;
            tcfg.hidden_size = kH;
            tcfg.ffn_size = kFfn;
            tcfg.n_heads = kHeads;
            tcfg.n_kv_heads = kKvHeads;
            tcfg.head_dim = kHeadDim;
            tcfg.rotary_dim = kRotaryDim;
            tcfg.is_gdn = is_gdn;
            tcfg.gdn_chunkwise_wy = true;
            tcfg.gdn_num_k_heads = kGdnK;
            tcfg.gdn_num_v_heads = kGdnV;
            tcfg.gdn_head_dim = kGdnHd;
            tcfg.gdn_conv_kernel = 4u;
            tcfg.gdn_rec_state_bf16 = true;
            tcfg.gdn_conv_w_tag = 16u;
            tcfg.attn_output_gate = true;
            tcfg.has_qk_norm = true;
            tcfg.fa_n_streams = kStreams;
            tcfg.fa_per_stream_kv_read = true;
            tcfg.fa_per_token_kv_write = true;
            for (uint32_t s = 0; s < kStreams; ++s) {
                tcfg.fa_kv_read_tags[s] = kMultiKvReadTags[s];
                tcfg.fa_kv_write_tags[s] = kMultiKvWriteTags[s];
            }
            tcfg.gdn_n_seqs = kStreams;
            tcfg.gdn_conv_slot_stride = 4096ULL;
            tcfg.gdn_rec_slot_stride = 65536ULL;
            tcfg.quant.is_gdn = is_gdn;
            tcfg.quant.group_size = 32u;
            tcfg.quant.q_bits = wbits_main;
            tcfg.quant.k_bits = wbits_main;
            tcfg.quant.v_bits = wbits_main;
            tcfg.quant.o_bits = (wbits_main == 5u) ? 6u : wbits_main;
            tcfg.quant.gate_bits = wbits_main;
            tcfg.quant.up_bits = wbits_main;
            tcfg.quant.down_bits = wbits_main;
            tcfg.quant.qkv_bits = wbits_main;
            tcfg.quant.z_bits = wbits_main;
            tcfg.quant.alpha_bits = 8u;
            tcfg.quant.beta_bits = 8u;
            tcfg.quant.ssm_out_bits = wbits_main;
            tcfg.neuron = nl;
            tcfg.rope_mask = rl;
            tcfg.skip_start_barrier = (seg_layers > 0u);
            tcfg.fuse_input_res_norm = (i > 0u);

            TransformerLayerConfig acfg = tcfg;
            acfg.skip_post_attn_res_norm = true;
            emit_transformer_attn_and_resnorm_4core(cmd, acfg, msg);
            emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, ar_elems, msg, c2c_seq);

            TransformerLayerConfig fcfg = tcfg;
            fcfg.skip_start_barrier = true;
            fcfg.ffn_starts_with_res_norm = true;
            fcfg.skip_end_residual = true;
            emit_transformer_ffn_4core(cmd, fcfg, msg);
            emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, ar_elems, msg, c2c_seq);

            ++seg_layers;
            if (i + 1u < kLayers && should_flush_c2c_prefill_segment(cmd, seg_layers, policy)) {
                verify_and_flush();
            }
        }
        if (seg_layers > 0u) verify_and_flush();
        ASSERT_TRUE(n_segs >= expect_min_segs);
    };

    // Adaptive production path: M=256 (from choose_c2c_prefill_token_cap), streams=8, 5/6-bit mixed quant -> 4x16L segments
    const uint32_t cap_64l_s8 = choose_c2c_prefill_token_cap(2048u, kStreams, kLayers, 0);
    ASSERT_EQ(cap_64l_s8, 256u);
    run_64l_chunked_audit(cap_64l_s8, /*env_chunk_layers=*/0, /*wbits_main=*/5u, /*expect_min_segs=*/4u);

    // Watermark safety guard: even if env requests 64 layers/seg at M=512, streams=8 (5/6-bit),
    // the per-core cmd_num watermark auto-splits into >=3 segments and prevents 20-bit cmd_id overflow!
    run_64l_chunked_audit(512u, /*env_chunk_layers=*/64, /*wbits_main=*/5u, /*expect_min_segs=*/3u);
}

// ============================================================================
// 7. Dual-Rank G3 Functional Emulation: 1-Launch vs Chunked C2C vs Host-TP
//    (100% BF16 Bit-Exact for both 2-Norm and 4-Norm Deferred Post-Norm)
// ============================================================================
TEST_CASE(c2c_projection_reduces_partial_stripes_and_scatter) {
    // Prime number of NPU groups per core leaves a short final stripe
    // crossing the previous L2 slice boundaries.
    Dq2MatMulConfig mm;
    mm.M = 512;
    mm.N = kCoreNum * 67 * kNpuNum;
    mm.K = 32;
    mm.force_tn = 8 * kNpuNum;
    const uint32_t bytes = mm.M * mm.N * 2;
    C2cProjection exchange{bytes, 1u};
    MultiCoreCmdBuffer cmd(kCoreNum, 0);
    const auto tiling = emit_dq2_matmul_4core(cmd, mm, &exchange);
    cmd.finalize();
    ASSERT_TRUE(exchange.emitted);
    ASSERT_EQ(exchange.sequence, 1u + div_up(mm.N / kCoreNum, tiling.tn));
    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

    std::array<IsaEmulator, 2> ranks;
    auto x = [](uint32_t i, uint32_t r) { return 1u + (i * 3 + r) % 7; };
    auto w = [](uint32_t j, uint32_t r) { return 1u + (j * 5 + r) % 11; };
    for (uint32_t r = 0; r < 2; ++r) {
        auto& emu = ranks[r];
        auto* in = emu.alloc_region(mm.tag_input, mm.M * mm.K * 2u);
        auto* wt = emu.alloc_region(mm.tag_weight, mm.N * mm.K / 2u);
        auto* q = emu.alloc_region(mm.tag_scale_zp, mm.N * 4u);
        std::memset(emu.alloc_region(mm.tag_output, bytes * 2u), 0xff, bytes * 2u);
        for (uint32_t i = 0; i < mm.M * mm.K; ++i) {
            const auto v = f32_to_bf16(float(x(i / mm.K, r)));
            std::memcpy(in + i * 2u, &v, sizeof(v));
        }
        for (uint32_t j = 0; j < mm.N; ++j) {
            std::memset(wt + j * mm.K / 2u, w(j, r) * 0x11u, mm.K / 2u);
            const auto scale = pack_dq2_scale_zp(f32_to_bf16(1.0f), 0);
            std::memcpy(q + j * 4u, &scale, sizeof(scale));
        }
    }
    ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(ranks[0], ranks[1], cmd, cmd, true).ok);
    std::vector<uint16_t> expected(mm.M * mm.N);
    for (uint32_t i = 0; i < mm.M; ++i) {
        for (uint32_t j = 0; j < mm.N; ++j) {
            const auto sum = x(i, 0) * w(j, 0) + x(i, 1) * w(j, 1);
            expected[i * mm.N + j] = f32_to_bf16(float(sum * mm.K));
        }
    }
    for (auto& rank : ranks)
        ASSERT_EQ(std::memcmp(rank.region_data(mm.tag_output), expected.data(), bytes), 0);

    // Multi-M tiling (tm = M/2) now allocates disjoint packed scratch per M-tile
    // and pipelines seamlessly across M-passes with bit-exact dual-rank parity.
    MultiCoreCmdBuffer split(kCoreNum, 0);
    mm.force_tm = mm.M / 2u;
    C2cProjection split_ex{bytes, 1u};
    emit_dq2_matmul_4core(split, mm, &split_ex);
    split.finalize();
    ASSERT_TRUE(split_ex.emitted && split.has_cdma());
    ASSERT_TRUE(verify_cmd_buffer(split).ok);
    for (auto& rank : ranks) std::memset(rank.region_data(mm.tag_output), 0xff, bytes * 2u);
    ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(ranks[0], ranks[1], split, split, true).ok);
    for (auto& rank : ranks)
        ASSERT_EQ(std::memcmp(rank.region_data(mm.tag_output), expected.data(), bytes), 0);

    // Non-contiguous output stride stays ineligible and leaves sequence untouched.
    MultiCoreCmdBuffer strided(kCoreNum, 0);
    const auto before = split_ex.sequence;
    mm.out_n_stride = mm.N + 64u;
    emit_dq2_matmul_4core(strided, mm, &split_ex);
    strided.finalize();
    ASSERT_TRUE(!split_ex.emitted && !strided.has_cdma());
    ASSERT_EQ(split_ex.sequence, before);
}

TEST_CASE(c2c_prefill_chunked_dual_rank_g3_bit_exact) {
    constexpr uint32_t kM = 16u; // Prefill (M > 8)
    constexpr uint32_t kLayers = 4u;
    constexpr uint32_t kH = 128u;
    constexpr uint32_t kFfn = 256u; // multiple of 64 -> fused SwiGLU
    constexpr uint32_t kHeads = 4u;
    constexpr uint32_t kKvHeads = 1u;
    constexpr uint32_t kHeadDim = 32u;
    constexpr uint32_t kKvBucket = 64u;
    constexpr uint32_t kMaxSeq = 64u;
    constexpr uint32_t kGroupSize = 32u;

    const NeuronLayout nl = plan_neuron_layout(kM, kH, kFfn, kHeads, kKvHeads, kHeadDim,
                                               /*attn_output_gate=*/false, 0, 0, 0,
                                               /*allocate_gate_up=*/false, false);
    const RopeMaskLayout rl = plan_rope_mask_layout(kM, kHeadDim, kKvBucket);
    const uint32_t q_dim = kHeads * kHeadDim;
    const uint32_t kv_dim = kKvHeads * kHeadDim;

    // Build deterministic 4-bit weight + F32 norm image per rank (distinct per rank for sharded weights)
    struct LayerImg {
        std::array<LayerWeightOffsets, kLayers> woff{};
        std::vector<uint8_t> weight_bytes;
        uint64_t kv_stride_bytes = 0;
        uint64_t kv_total_bytes = 0;
    };

    auto make_rank_weights = [&](uint32_t rank_seed, bool has_4norm) -> LayerImg {
        LayerImg img;
        uint64_t cur = 0;
        auto alloc_aligned = [&](size_t bytes) -> uint64_t {
            const uint64_t off = cur;
            cur += align_up_sz(bytes, 256u);
            return off;
        };

        struct PendingF32 { uint64_t off; uint32_t len; uint32_t seed; float base; float amp; };
        struct PendingQ4 { uint64_t w_off; uint64_t q_off; uint32_t N; uint32_t K; uint32_t seed; };
        std::vector<PendingF32> f32s;
        std::vector<PendingQ4> q4s;

        auto add_norm = [&](uint32_t len, uint32_t seed, float base) {
            const uint64_t off = alloc_aligned(len * sizeof(float));
            f32s.push_back({off, len, seed, base, 0.15f});
            return off;
        };
        auto add_q4 = [&](uint32_t N, uint32_t K, uint64_t& w_off, uint64_t& q_off, uint32_t seed) {
            w_off = alloc_aligned(static_cast<size_t>(N) * (K / 2u));
            q_off = alloc_aligned(static_cast<size_t>(N) * (K / kGroupSize) * sizeof(uint32_t));
            q4s.push_back({w_off, q_off, N, K, seed});
        };

        for (uint32_t l = 0; l < kLayers; ++l) {
            auto& w = img.woff[l];
            // Replicated norm weights (identical across ranks)
            w.attn_norm_w = add_norm(kH, 100u + l * 10u, 1.0f);
            w.ffn_norm_w  = add_norm(kH, 200u + l * 10u, 1.0f);
            w.q_norm_w    = add_norm(kHeadDim, 300u + l * 10u, 1.0f);
            w.k_norm_w    = add_norm(kHeadDim, 400u + l * 10u, 1.0f);
            if (has_4norm) {
                w.attn_post_norm_w = add_norm(kH, 500u + l * 10u, 0.9f);
                w.ffn_post_norm_w  = add_norm(kH, 600u + l * 10u, 0.85f);
            }
            // Rank-sharded projections (distinct per rank!)
            const uint32_t rs = rank_seed * 10000u + l * 100u;
            add_q4(q_dim,  kH,   w.q_w,    w.q_q,    rs + 1u);
            add_q4(kv_dim, kH,   w.k_w,    w.k_q,    rs + 2u);
            add_q4(kv_dim, kH,   w.v_w,    w.v_q,    rs + 3u);
            add_q4(kH,     q_dim,w.o_w,    w.o_q,    rs + 4u);
            add_q4(kFfn,   kH,   w.gate_w, w.gate_q, rs + 5u);
            add_q4(kFfn,   kH,   w.up_w,   w.up_q,   rs + 6u);
            add_q4(kH,     kFfn, w.down_w, w.down_q, rs + 7u);
        }

        img.weight_bytes.assign(align_up_sz(static_cast<size_t>(cur), 4096u), 0);
        for (const auto& f : f32s) {
            auto* dst = reinterpret_cast<float*>(img.weight_bytes.data() + f.off);
            for (uint32_t i = 0; i < f.len; ++i) {
                const float delta = static_cast<float>(static_cast<int>((i * 13u + f.seed) % 19u) - 9) / 9.0f;
                dst[i] = f.base + f.amp * delta;
            }
        }
        for (const auto& q : q4s) {
            uint8_t* wp = img.weight_bytes.data() + q.w_off;
            const size_t n_bytes = static_cast<size_t>(q.N) * (q.K / 2u);
            for (size_t i = 0; i < n_bytes; ++i) {
                const uint8_t lo = static_cast<uint8_t>((i * 7u + q.seed) & 0xFu);
                const uint8_t hi = static_cast<uint8_t>((i * 11u + q.seed + 3u) & 0xFu);
                wp[i] = static_cast<uint8_t>(lo | (hi << 4));
            }
            auto* qp = reinterpret_cast<uint32_t*>(img.weight_bytes.data() + q.q_off);
            const size_t n_groups = static_cast<size_t>(q.N) * (q.K / kGroupSize);
            for (size_t g = 0; g < n_groups; ++g) {
                const float sc = 0.015f + 0.005f * static_cast<float>((g + q.seed) % 5u);
                const float zp = 7.5f;
                qp[g] = pack_dq2_scale_zp(f32_to_bf16(sc), f32_to_bf16(zp));
            }
        }
        img.kv_stride_bytes = align_up_sz(static_cast<size_t>(kKvHeads) * kMaxSeq * kHeadDim * sizeof(uint16_t), 4096u);
        img.kv_total_bytes = img.kv_stride_bytes * kLayers;
        return img;
    };

    // Common initial hidden input [kM, kH] BF16 and RoPE + causal mask
    std::vector<uint16_t> init_hidden(static_cast<size_t>(kM) * kH);
    for (size_t i = 0; i < init_hidden.size(); ++i) {
        const float v = static_cast<float>(static_cast<int>((i * 17u + 5u) % 41u) - 20) * 0.05f;
        init_hidden[i] = f32_to_bf16(v);
    }
    std::vector<uint8_t> init_rope_mask(static_cast<size_t>(rl.total_bytes), 0);
    {
        auto* cos_p = reinterpret_cast<float*>(init_rope_mask.data() + rl.cos_off);
        auto* sin_p = reinterpret_cast<float*>(init_rope_mask.data() + rl.sin_off);
        auto* mask_p = reinterpret_cast<float*>(init_rope_mask.data() + rl.mask_off);
        for (uint32_t m = 0; m < kM; ++m) {
            for (uint32_t d = 0; d < kHeadDim / 2u; ++d) {
                const float ang = static_cast<float>(m) * 0.1f / static_cast<float>(1u + d);
                cos_p[m * (kHeadDim / 2u) + d] = std::cos(ang);
                sin_p[m * (kHeadDim / 2u) + d] = std::sin(ang);
            }
            for (uint32_t k = 0; k < kKvBucket; ++k) {
                mask_p[m * kKvBucket + k] = (k <= m) ? 0.0f : -1e9f;
            }
        }
    }

    auto verify_topology = [&](bool has_4norm, bool do_embd_norm) {
        const std::array<LayerImg, 2> imgs = {
            make_rank_weights(1u, has_4norm),
            make_rank_weights(2u, has_4norm),
        };

        auto make_layer_cfg = [&](size_t r, uint32_t l) {
            TransformerLayerConfig cfg;
            cfg.M = kM;
            cfg.kv_bucket = kKvBucket;
            cfg.max_seq = kMaxSeq;
            cfg.hidden_size = kH;
            cfg.ffn_size = kFfn;
            cfg.n_heads = kHeads;
            cfg.n_kv_heads = kKvHeads;
            cfg.head_dim = kHeadDim;
            cfg.rotary_dim = kHeadDim;
            cfg.has_qk_norm = true;
            cfg.has_attn_post_norm = has_4norm;
            cfg.attn_post_norm_eps = 1e-6f;
            cfg.has_ffn_post_norm = has_4norm;
            cfg.ffn_post_norm_eps = 1e-6f;
            cfg.use_multi_proj = true;
            cfg.use_fused_swiglu = true;
            cfg.use_fused_res_norm = true;
            cfg.use_k_outer_resident_y = true;
            cfg.quant.group_size = kGroupSize;
            cfg.neuron = nl;
            cfg.rope_mask = rl;
            cfg.weights = imgs[r].woff[l];
            cfg.kv_k_layer_offset = l * imgs[r].kv_stride_bytes;
            cfg.kv_v_layer_offset = l * imgs[r].kv_stride_bytes;
            return cfg;
        };

        auto init_emu_pair = [&](std::array<IsaEmulator, 2>& emus) {
            for (size_t r = 0; r < 2u; ++r) {
                emus[r].clear_regions();
                emus[r].alloc_region(kTagActNeuron, static_cast<size_t>(nl.total_bytes), true, true);
                emus[r].write_region(kTagActNeuron, nl.hidden, init_hidden.data(),
                                     init_hidden.size() * sizeof(uint16_t));
                emus[r].alloc_region(kTagLayerWeights, imgs[r].weight_bytes.size(), false, false);
                emus[r].write_region(kTagLayerWeights, 0, imgs[r].weight_bytes.data(),
                                     imgs[r].weight_bytes.size());
                emus[r].alloc_region(kTagRopeMask, init_rope_mask.size(), false, false);
                emus[r].write_region(kTagRopeMask, 0, init_rope_mask.data(), init_rope_mask.size());
                emus[r].alloc_region(kTagKvKRead, static_cast<size_t>(imgs[r].kv_total_bytes), true, false);
                emus[r].alloc_region(kTagKvVRead, static_cast<size_t>(imgs[r].kv_total_bytes), true, false);
                emus[r].bind_alias_region(kTagKvKWrite, kTagKvKRead, 0,
                                          static_cast<size_t>(imgs[r].kv_total_bytes), true);
                emus[r].bind_alias_region(kTagKvVWrite, kTagKvVRead, 0,
                                          static_cast<size_t>(imgs[r].kv_total_bytes), true);
            }
        };

        auto read_final_hidden = [&](const IsaEmulator& emu) -> std::vector<uint16_t> {
            const size_t n = static_cast<size_t>(kM) * kH;
            std::vector<uint16_t> h(n), p(n);
            emu.read_region(kTagActNeuron, nl.hidden, h.data(), n * sizeof(uint16_t));
            emu.read_region(kTagActNeuron, nl.proj_tmp, p.data(), n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) {
                h[i] = f32_to_bf16(bf16_to_f32(h[i]) + bf16_to_f32(p[i]));
            }
            return h;
        };

        // Helper: build C2C program segments for rank r using exact production flushing loop
        auto build_c2c_segs = [&](size_t r, const C2cPrefillChunkPolicy& policy)
            -> std::vector<std::unique_ptr<MultiCoreCmdBuffer>> {
            std::vector<std::unique_ptr<MultiCoreCmdBuffer>> segs;
            auto cmd = std::make_unique<MultiCoreCmdBuffer>(4, 0);
            uint16_t msg = 0x18;
            uint32_t c2c_seq = 0;
            uint32_t seg_layers = 0;
            const uint32_t ar_elems = kM * kH;
            auto adv_msg = [&]() -> uint16_t {
                uint16_t m = msg;
                msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
                return m;
            };
            if (do_embd_norm) {
                RmsNormConfig en;
                en.M = kM;
                en.hidden = kH;
                en.eps = 1e-6f;
                en.has_weight = false;
                en.tag_input = kTagActNeuron;
                en.tag_output = kTagActNeuron;
                en.offset_input = nl.hidden;
                en.offset_output = nl.hidden;
                en.emit_end_barrier = true;
                en.barrier_msg_id = adv_msg();
                emit_rmsnorm_4core(*cmd, en);
            }
            for (uint32_t l = 0; l < kLayers; ++l) {
                TransformerLayerConfig tcfg = make_layer_cfg(r, l);
                const bool is_first_in_seg = (seg_layers == 0u);
                tcfg.skip_start_barrier = (!is_first_in_seg) || (l == 0u && do_embd_norm);
                tcfg.fuse_input_res_norm = (l > 0u);

                TransformerLayerConfig acfg = tcfg;
                acfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(*cmd, acfg, msg);
                emit_c2c_allreduce_bf16_2chip(*cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, ar_elems, msg, c2c_seq);

                TransformerLayerConfig fcfg = tcfg;
                fcfg.skip_start_barrier = true;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = has_4norm;
                emit_transformer_ffn_4core(*cmd, fcfg, msg);
                emit_c2c_allreduce_bf16_2chip(*cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, ar_elems, msg, c2c_seq);

                if (has_4norm) {
                    RmsNormConfig rn;
                    rn.M = kM;
                    rn.hidden = kH;
                    rn.eps = fcfg.ffn_post_norm_eps;
                    rn.tag_input = kTagActNeuron;
                    rn.offset_input = nl.proj_tmp;
                    rn.tag_weight = kTagLayerWeights;
                    rn.offset_weight = fcfg.weights.ffn_post_norm_w;
                    rn.tag_output = kTagActNeuron;
                    rn.offset_output = nl.proj_tmp;
                    rn.emit_end_barrier = true;
                    rn.barrier_msg_id = adv_msg();
                    emit_rmsnorm_4core(*cmd, rn);
                }

                ++seg_layers;
                if (l + 1u < kLayers && should_flush_c2c_prefill_segment(*cmd, seg_layers, policy)) {
                    cmd->finalize();
                    segs.push_back(std::move(cmd));
                    cmd = std::make_unique<MultiCoreCmdBuffer>(4, 0);
                    msg = 0x18;
                    c2c_seq = 0;
                    seg_layers = 0;
                }
            }
            if (seg_layers > 0u) {
                cmd->finalize();
                segs.push_back(std::move(cmd));
            }
            return segs;
        };

        auto run_c2c_policy = [&](const C2cPrefillChunkPolicy& policy, size_t expect_segs,
                                  std::vector<uint16_t>& out_r0, std::vector<uint16_t>& out_r1) {
            auto segs0 = build_c2c_segs(0u, policy);
            auto segs1 = build_c2c_segs(1u, policy);
            ASSERT_EQ(segs0.size(), expect_segs);
            ASSERT_EQ(segs1.size(), expect_segs);

            std::array<IsaEmulator, 2> emus;
            init_emu_pair(emus);
            for (size_t s = 0; s < expect_segs; ++s) {
                EmuResult r = IsaEmulator::execute_dual_rank_c2c(
                    emus[0], emus[1], *segs0[s], *segs1[s], /*poison_lmem=*/true);
                ASSERT_TRUE(r.ok);
            }
            out_r0 = read_final_hidden(emus[0]);
            out_r1 = read_final_hidden(emus[1]);
        };

        // 1. 1-Launch single-segment C2C
        C2cPrefillChunkPolicy pol_1seg;
        pol_1seg.enabled = false;
        std::vector<uint16_t> ref_1seg_r0, ref_1seg_r1;
        run_c2c_policy(pol_1seg, 1u, ref_1seg_r0, ref_1seg_r1);

        // 2. Multi-segment chunked C2C (2 segments of 2 layers, and 4 segments of 1 layer)
        const C2cPrefillChunkPolicy pol_2seg = resolve_c2c_prefill_chunk_policy(kM, kLayers, 2);
        const C2cPrefillChunkPolicy pol_4seg = resolve_c2c_prefill_chunk_policy(kM, kLayers, 1);
        std::vector<uint16_t> chk2_r0, chk2_r1, chk4_r0, chk4_r1;
        run_c2c_policy(pol_2seg, 2u, chk2_r0, chk2_r1);
        run_c2c_policy(pol_4seg, 4u, chk4_r0, chk4_r1);

        // Bind separate weight and KV bases to the same immutable layer.
        // Compare both ranks against the fully fused command stream, including
        // the previous FFN residual at every layer boundary.
        if (!has_4norm && !do_embd_norm) {
            std::array<IsaEmulator, 2> emus;
            init_emu_pair(emus);
            constexpr uint8_t weights = 21, keys = 22, values = 23;
            for (size_t r = 0; r < 2; ++r) {
                auto& emu = emus[r];
                const auto& img = imgs[r];
                emu.alloc_region(weights, img.weight_bytes.size(), false, false);
                emu.write_region(weights, 0, img.weight_bytes.data(), img.weight_bytes.size());
                emu.alloc_region(keys, img.kv_total_bytes, true, false);
                emu.alloc_region(values, img.kv_total_bytes, true, false);
            }
            std::array<MultiCoreCmdBuffer, 2> templates;
            for (uint32_t i = 0; i < kLayers; ++i) {
                std::array<MultiCoreCmdBuffer, 2> cmds;
                for (size_t r = 0; r < 2; ++r) {
                    auto cfg = make_layer_cfg(r, i);
                    cfg.fuse_input_res_norm = i > 0;
                    auto bindings = backend::unbind_tp_prefill_layer(cfg);
                    if (i < 2) {
                        uint16_t msg = 0x18;
                        uint32_t seq = 0;
                        templates[i] = MultiCoreCmdBuffer(CoreTopology{});
                        backend::append_tp_pair_layer(templates[i], cfg, msg, seq);
                        templates[i].finalize();
                    }
                    auto& cmd = cmds[r];
                    cmd = templates[i > 0];
                    auto bases = bindings.rebase(detail::LayerBindings::usage(cmd));
                    ASSERT_TRUE(bindings.apply(cmd) > 0);
                    ASSERT_TRUE(verify_cmd_buffer(cmd).ok);
                    const auto& img = imgs[r];
                    auto bind = [&](uint8_t tag, uint8_t store, uint64_t size) {
                        ASSERT_TRUE(bases[tag] < size);
                        emus[r].bind_alias_region(tag, store, bases[tag], size - bases[tag], store != weights);
                    };
                    bind(kTagLayerWeights, weights, img.weight_bytes.size());
                    bind(kTagKvKRead, keys, img.kv_total_bytes);
                    bind(kTagKvKWrite, keys, img.kv_total_bytes);
                    bind(kTagKvVRead, values, img.kv_total_bytes);
                    bind(kTagKvVWrite, values, img.kv_total_bytes);
                }
                ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(
                    emus[0], emus[1], cmds[0], cmds[1], /*poison_lmem=*/true).ok);
            }
            ASSERT_TRUE(read_final_hidden(emus[0]) == ref_1seg_r0);
            ASSERT_TRUE(read_final_hidden(emus[1]) == ref_1seg_r1);
        }

        // 3. Host-TP reference (per-layer Attn + host BF16 sum AR + FFN + host BF16 sum AR [+ post-AR norm])
        std::array<IsaEmulator, 2> host_emus;
        init_emu_pair(host_emus);
        auto host_ar_proj_tmp = [&]() {
            const size_t n = static_cast<size_t>(kM) * kH;
            std::vector<uint16_t> p0(n), p1(n);
            host_emus[0].read_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
            host_emus[1].read_region(kTagActNeuron, nl.proj_tmp, p1.data(), n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) {
                p0[i] = f32_to_bf16(bf16_to_f32(p0[i]) + bf16_to_f32(p1[i]));
            }
            host_emus[0].write_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
            host_emus[1].write_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
        };
        if (do_embd_norm) {
            for (size_t r = 0; r < 2u; ++r) {
                MultiCoreCmdBuffer ecmd(4, 0);
                RmsNormConfig en;
                en.M = kM; en.hidden = kH; en.eps = 1e-6f; en.has_weight = false;
                en.tag_input = kTagActNeuron; en.tag_output = kTagActNeuron;
                en.offset_input = nl.hidden; en.offset_output = nl.hidden;
                en.emit_end_barrier = true; en.barrier_msg_id = 0x18;
                emit_rmsnorm_4core(ecmd, en);
                ecmd.finalize();
                ASSERT_TRUE(host_emus[r].execute(ecmd, true).ok);
            }
        }
        for (uint32_t l = 0; l < kLayers; ++l) {
            for (size_t r = 0; r < 2u; ++r) {
                TransformerLayerConfig acfg = make_layer_cfg(r, l);
                acfg.skip_start_barrier = false;
                acfg.fuse_input_res_norm = (l > 0u);
                acfg.skip_post_attn_res_norm = true;
                MultiCoreCmdBuffer acmd(4, 0);
                uint16_t msg = 0x18;
                emit_transformer_attn_and_resnorm_4core(acmd, acfg, msg);
                acmd.finalize();
                ASSERT_TRUE(host_emus[r].execute(acmd, true).ok);
            }
            host_ar_proj_tmp();
            for (size_t r = 0; r < 2u; ++r) {
                TransformerLayerConfig fcfg = make_layer_cfg(r, l);
                fcfg.skip_start_barrier = false;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                fcfg.defer_ffn_post_norm = has_4norm;
                MultiCoreCmdBuffer fcmd(4, 0);
                uint16_t msg = 0x18;
                emit_transformer_ffn_4core(fcmd, fcfg, msg);
                fcmd.finalize();
                ASSERT_TRUE(host_emus[r].execute(fcmd, true).ok);
            }
            host_ar_proj_tmp();
            if (has_4norm) {
                for (size_t r = 0; r < 2u; ++r) {
                    MultiCoreCmdBuffer pcmd(4, 0);
                    RmsNormConfig rn;
                    rn.M = kM; rn.hidden = kH; rn.eps = 1e-6f;
                    rn.tag_input = kTagActNeuron; rn.offset_input = nl.proj_tmp;
                    rn.tag_weight = kTagLayerWeights; rn.offset_weight = imgs[r].woff[l].ffn_post_norm_w;
                    rn.tag_output = kTagActNeuron; rn.offset_output = nl.proj_tmp;
                    rn.emit_end_barrier = true; rn.barrier_msg_id = 0x18;
                    emit_rmsnorm_4core(pcmd, rn);
                    pcmd.finalize();
                    ASSERT_TRUE(host_emus[r].execute(pcmd, true).ok);
                }
            }
        }
        const std::vector<uint16_t> host_r0 = read_final_hidden(host_emus[0]);
        const std::vector<uint16_t> host_r1 = read_final_hidden(host_emus[1]);

        // Assert non-trivial finite outputs AND 100% bit-exact BF16 equality across all 3 methods & both ranks!
        double energy = 0.0;
        for (size_t i = 0; i < ref_1seg_r0.size(); ++i) {
            const float v = bf16_to_f32(ref_1seg_r0[i]);
            ASSERT_TRUE(std::isfinite(v));
            energy += static_cast<double>(v) * static_cast<double>(v);
            ASSERT_EQ(ref_1seg_r0[i], ref_1seg_r1[i]);
            ASSERT_EQ(chk2_r0[i], ref_1seg_r0[i]);
            ASSERT_EQ(chk2_r1[i], ref_1seg_r0[i]);
            ASSERT_EQ(chk4_r0[i], ref_1seg_r0[i]);
            ASSERT_EQ(chk4_r1[i], ref_1seg_r0[i]);
            ASSERT_EQ(host_r0[i], ref_1seg_r0[i]);
            ASSERT_EQ(host_r1[i], ref_1seg_r0[i]);
        }
        ASSERT_TRUE(energy > 1.0);
    };

    // Case A: Standard 2-Norm Dense Full-TP (M=16, 4 layers)
    verify_topology(/*has_4norm=*/false, /*do_embd_norm=*/false);
    // Case B: 4-Norm Sandwich + Deferred FFN Post-Norm + Unweighted embd_norm (M=16, 4 layers)
    verify_topology(/*has_4norm=*/true, /*do_embd_norm=*/true);
}

// ============================================================================
// 8. Decode 1-Launch Guard (M <= 8 MUST Never Chunk)
// ============================================================================
TEST_CASE(c2c_decode_single_launch_guard) {
    // Policy-level guard across all Decode M in [1..8], deep layer counts, and aggressive env overrides
    for (uint32_t M : {1u, 2u, 4u, 8u}) {
        for (size_t n_layers : {size_t(1), size_t(32), size_t(64), size_t(80)}) {
            for (int env_l : {0, 1, 4, 8, 16}) {
                const C2cPrefillChunkPolicy pol = resolve_c2c_prefill_chunk_policy(M, n_layers, env_l);
                ASSERT_TRUE(!pol.enabled);
                ASSERT_EQ(pol.max_layers_per_seg, 0u);
            }
        }
    }

    // End-to-end build guard: 20-layer C2C Decode (M=1 and M=8) emits EXACTLY 1 segment even if env=4,
    // while Prefill M=9 emits 2 segments (default 16+4) and 5 segments (env=4).
    auto count_segments_built = [](uint32_t M, uint32_t n_layers, int env_l) -> size_t {
        const C2cPrefillChunkPolicy pol = resolve_c2c_prefill_chunk_policy(M, n_layers, env_l);
        const NeuronLayout nl = plan_neuron_layout(M, 128u, 256u, 4u, 1u, 32u, false, 0, 0, 0, false, false);
        MultiCoreCmdBuffer cmd(4, 0);
        uint16_t msg = 0x18;
        uint32_t c2c_seq = 0;
        uint32_t seg_layers = 0;
        size_t n_segs = 0;
        for (uint32_t i = 0; i < n_layers; ++i) {
            emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp, M * 128u, msg, c2c_seq);
            ++seg_layers;
            if (i + 1u < n_layers && should_flush_c2c_prefill_segment(cmd, seg_layers, pol)) {
                cmd.finalize();
                ++n_segs;
                cmd = MultiCoreCmdBuffer(4, 0);
                msg = 0x18;
                c2c_seq = 0;
                seg_layers = 0;
            }
        }
        if (seg_layers > 0u) {
            cmd.finalize();
            ++n_segs;
        }
        return n_segs;
    };

    ASSERT_EQ(count_segments_built(1u, 20u, 0), 1u);
    ASSERT_EQ(count_segments_built(1u, 20u, 4), 1u);
    ASSERT_EQ(count_segments_built(8u, 20u, 0), 1u);
    ASSERT_EQ(count_segments_built(8u, 20u, 4), 1u);
    ASSERT_EQ(count_segments_built(9u, 20u, 0), 2u);
    ASSERT_EQ(count_segments_built(9u, 20u, 4), 5u);
}

// ============================================================================
// 9. Multi-Stream C2C Prefill Adaptive ab_half_cap Boundary Tests
// ============================================================================
TEST_CASE(c2c_prefill_token_cap_adaptive_policy) {
    // Single-stream (streams == 1): MUST keep full 512-token cap regardless of model depth!
    ASSERT_EQ(choose_c2c_prefill_token_cap(512u,  1u, 32u, 0), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 1u, 64u, 0), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 1u, 80u, 0), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(192u,  1u, 64u, 0), 192u);

    // Shallow multi-stream (n_layers < 48): keeps <= 512 aligned to streams
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 2u, 32u, 0), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 4u, 32u, 0), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 8u, 32u, 0), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 8u, 47u, 0), 512u);

    // Deep multi-stream (streams > 1 && n_layers >= 48): narrows to <= 256 and divisible by streams
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 2u, 48u, 0), 256u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 4u, 48u, 0), 256u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 8u, 48u, 0), 256u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 2u, 64u, 0), 256u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 4u, 64u, 0), 256u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 8u, 64u, 0), 256u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 3u, 64u, 0), 255u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 6u, 64u, 0), 252u);

    // Small M below cap stays bounded by M and divisible by streams
    ASSERT_EQ(choose_c2c_prefill_token_cap(128u, 8u, 64u, 0), 128u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(64u,  4u, 64u, 0), 64u);

    // Explicit env override within [32, 512] + streams alignment
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 8u, 64u, 128), 128u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 8u, 64u, 512), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 8u, 64u, 999), 512u);
    ASSERT_EQ(choose_c2c_prefill_token_cap(2048u, 1u, 64u, 192), 192u);
}

// ============================================================================
// 10. Dual-Rank C2C Broadcast + Half-Exchange Functional Simulation (Bit-Exact)
// ============================================================================
TEST_CASE(c2c_broadcast_and_exchange_dual_rank_sim) {
    // 1. Broadcast (Rank 0 -> Rank 1): small (4 KiB Core 3) + large (32 KiB 4-core)
    for (uint32_t n_bytes : {4096u, 10240u, 32768u}) {
        MultiCoreCmdBuffer cmd0(4, 0), cmd1(4, 0);
        uint16_t msg0 = 0x18, msg1 = 0x18;
        uint32_t seq0 = 0, seq1 = 0;
        const uint64_t off = 4096ULL;
        emit_c2c_broadcast_2chip(cmd0, 0u, kTagActNeuron, off, n_bytes, msg0, seq0, true);
        emit_c2c_broadcast_2chip(cmd1, 1u, kTagActNeuron, off, n_bytes, msg1, seq1, true);
        cmd0.finalize();
        cmd1.finalize();

        ASSERT_TRUE(verify_cmd_buffer(cmd0).ok);
        ASSERT_TRUE(verify_cmd_buffer(cmd1).ok);

        IsaEmulator e0, e1;
        e0.alloc_region(kTagActNeuron, off + n_bytes + 4096ULL);
        e1.alloc_region(kTagActNeuron, off + n_bytes + 4096ULL);
        std::vector<uint8_t> src(n_bytes), poison(n_bytes, 0xA5);
        for (uint32_t i = 0; i < n_bytes; ++i) {
            src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
        }
        e0.write_region(kTagActNeuron, off, src.data(), n_bytes);
        e1.write_region(kTagActNeuron, off, poison.data(), n_bytes);

        auto res = IsaEmulator::execute_dual_rank_c2c(e0, e1, cmd0, cmd1);
        ASSERT_TRUE(res.ok);

        std::vector<uint8_t> out0(n_bytes), out1(n_bytes);
        e0.read_region(kTagActNeuron, off, out0.data(), n_bytes);
        e1.read_region(kTagActNeuron, off, out1.data(), n_bytes);
        ASSERT_EQ(std::memcmp(out0.data(), src.data(), n_bytes), 0);
        ASSERT_EQ(std::memcmp(out1.data(), src.data(), n_bytes), 0);
    }

    // 2. Half-Exchange FP32 (Rank 0 [0..127] <-> Rank 1 [128..255])
    {
        const uint32_t half_elems = 128u;
        const uint64_t base_off = 4096ULL;
        MultiCoreCmdBuffer cmd0(4, 0), cmd1(4, 0);
        uint16_t msg0 = 0x18, msg1 = 0x18;
        uint32_t seq0 = 0, seq1 = 0;
        emit_c2c_exchange_halves_f32_2chip(cmd0, 0u, kTagActNeuron, base_off, half_elems, msg0, seq0, true);
        emit_c2c_exchange_halves_f32_2chip(cmd1, 1u, kTagActNeuron, base_off, half_elems, msg1, seq1, true);
        cmd0.finalize();
        cmd1.finalize();

        ASSERT_TRUE(verify_cmd_buffer(cmd0).ok);
        ASSERT_TRUE(verify_cmd_buffer(cmd1).ok);

        IsaEmulator e0, e1;
        e0.alloc_region(kTagActNeuron, base_off + 4096ULL);
        e1.alloc_region(kTagActNeuron, base_off + 4096ULL);
        std::vector<float> full(2u * half_elems);
        for (uint32_t i = 0; i < 2u * half_elems; ++i) {
            full[i] = -3.5f + 0.03125f * static_cast<float>(i);
        }
        std::vector<float> r0_init(2u * half_elems, -999.0f);
        std::vector<float> r1_init(2u * half_elems, +999.0f);
        std::copy(full.begin(), full.begin() + half_elems, r0_init.begin());
        std::copy(full.begin() + half_elems, full.end(), r1_init.begin() + half_elems);
        e0.write_region(kTagActNeuron, base_off, r0_init.data(), r0_init.size() * sizeof(float));
        e1.write_region(kTagActNeuron, base_off, r1_init.data(), r1_init.size() * sizeof(float));

        auto res = IsaEmulator::execute_dual_rank_c2c(e0, e1, cmd0, cmd1);
        ASSERT_TRUE(res.ok);

        std::vector<float> got0(2u * half_elems), got1(2u * half_elems);
        e0.read_region(kTagActNeuron, base_off, got0.data(), got0.size() * sizeof(float));
        e1.read_region(kTagActNeuron, base_off, got1.data(), got1.size() * sizeof(float));
        ASSERT_EQ(std::memcmp(got0.data(), full.data(), full.size() * sizeof(float)), 0);
        ASSERT_EQ(std::memcmp(got1.data(), full.data(), full.size() * sizeof(float)), 0);
    }
}

// ============================================================================
// 11. C2C L2 Ping-Pong (Multi-Chunk + Tail) & Fused Prefill AR + ResidualRmsNorm
// ============================================================================
TEST_CASE(c2c_pingpong_allreduce_and_fused_prefill_resnorm_bit_exact) {
    // 1. Multi-chunk 512 KiB L2 SRAM ping-pong + uneven tail (2 full chunks + 128 elems = 524,416 BF16 = 1.0 MiB + 256 B)
    {
        const uint32_t n_elems = 524288u + 128u;
        const uint64_t off = 4096ULL;
        const size_t n_bytes = static_cast<size_t>(n_elems) * sizeof(uint16_t);
        std::vector<uint16_t> a0(n_elems), a1(n_elems), expected(n_elems);
        for (uint32_t i = 0; i < n_elems; ++i) {
            const float v0 = -1.5f + 0.003125f * static_cast<float>(i % 997u);
            const float v1 =  1.25f - 0.0025f * static_cast<float>((i * 7u) % 883u);
            a0[i] = f32_to_bf16(v0);
            a1[i] = f32_to_bf16(v1);
            expected[i] = f32_to_bf16(bf16_to_f32(a0[i]) + bf16_to_f32(a1[i]));
        }

        auto run_ar = [&](bool disable_pingpong) -> std::vector<uint16_t> {
            if (disable_pingpong) setenv("CV84X6_NO_C2C_PINGPONG", "1", 1);
            else unsetenv("CV84X6_NO_C2C_PINGPONG");
            MultiCoreCmdBuffer cmd(4, 0);
            uint16_t msg = 0x18;
            uint32_t seq = 0;
            emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, off, off, n_elems, msg, seq, true);
            cmd.finalize();
            unsetenv("CV84X6_NO_C2C_PINGPONG");
            ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

            DualRankC2cSim sim;
            sim.init(off + n_bytes + 4096ULL, cmd);
            std::memcpy(sim.chips[0].ddr.data() + off, a0.data(), n_bytes);
            std::memcpy(sim.chips[1].ddr.data() + off, a1.data(), n_bytes);
            sim.run();

            std::vector<uint16_t> out0(n_elems), out1(n_elems);
            std::memcpy(out0.data(), sim.chips[0].ddr.data() + off, n_bytes);
            std::memcpy(out1.data(), sim.chips[1].ddr.data() + off, n_bytes);
            ASSERT_EQ(std::memcmp(out0.data(), out1.data(), n_bytes), 0);
            return out0;
        };

        const auto out_pp = run_ar(/*disable_pingpong=*/false);
        const auto out_sb = run_ar(/*disable_pingpong=*/true);
        ASSERT_EQ(std::memcmp(out_pp.data(), expected.data(), n_bytes), 0);
        ASSERT_EQ(std::memcmp(out_pp.data(), out_sb.data(), n_bytes), 0);
    }

    // 2. Fused Prefill C2C_AR + Double-Buffered ResidualRmsNorm (M=64, H=256) bit-exact across ranks
    {
        const uint32_t M = 64u, H = 256u;
        const size_t n_elems = static_cast<size_t>(M) * H;
        const size_t n_bytes = n_elems * sizeof(uint16_t);
        const uint64_t off_hid = 4096ULL;
        const uint64_t off_proj = align_up_sz(off_hid + n_bytes, 4096ULL);
        const uint64_t off_norm = align_up_sz(off_proj + n_bytes, 4096ULL);
        const uint64_t off_w = 0ULL;
        const float eps = 1e-6f;

        std::vector<uint16_t> hid(n_elems), p0(n_elems), p1(n_elems);
        std::vector<float> w(H);
        for (uint32_t j = 0; j < H; ++j) w[j] = 0.75f + 0.002f * static_cast<float>(j);
        for (size_t i = 0; i < n_elems; ++i) {
            hid[i] = f32_to_bf16(-0.5f + 0.004f * static_cast<float>(i % 251u));
            p0[i] = f32_to_bf16(0.25f - 0.002f * static_cast<float>((i * 5u) % 199u));
            p1[i] = f32_to_bf16(-0.15f + 0.003f * static_cast<float>((i * 11u) % 173u));
        }

        MultiCoreCmdBuffer cmd(4, 0);
        uint16_t msg = 0x18;
        uint32_t seq = 0;
        emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, off_proj, off_proj, M * H, msg, seq, true);
        ResidualRmsNormConfig rrn;
        rrn.M = M; rrn.hidden = H; rrn.eps = eps;
        rrn.tag_a = rrn.tag_b = rrn.tag_hidden_out = rrn.tag_norm_out = kTagActNeuron;
        rrn.tag_weight = kTagLayerWeights;
        rrn.offset_a = off_hid; rrn.offset_b = off_proj;
        rrn.offset_hidden_out = off_hid; rrn.offset_norm_out = off_norm;
        rrn.offset_weight = off_w;
        rrn.emit_end_barrier = true; rrn.barrier_msg_id = msg++;
        emit_residual_rmsnorm_4core(cmd, rrn);
        cmd.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd).ok);

        IsaEmulator e0, e1;
        for (auto* e : {&e0, &e1}) {
            e->alloc_region(kTagActNeuron, off_norm + n_bytes + 4096ULL);
            e->alloc_region(kTagLayerWeights, H * sizeof(float) + 4096ULL);
            e->write_region(kTagActNeuron, off_hid, hid.data(), n_bytes);
            e->write_region(kTagLayerWeights, off_w, w.data(), H * sizeof(float));
        }
        e0.write_region(kTagActNeuron, off_proj, p0.data(), n_bytes);
        e1.write_region(kTagActNeuron, off_proj, p1.data(), n_bytes);

        auto res = IsaEmulator::execute_dual_rank_c2c(e0, e1, cmd, cmd);
        ASSERT_TRUE(res.ok);

        std::vector<uint16_t> h0(n_elems), h1(n_elems), n0(n_elems), n1(n_elems);
        e0.read_region(kTagActNeuron, off_hid, h0.data(), n_bytes);
        e1.read_region(kTagActNeuron, off_hid, h1.data(), n_bytes);
        e0.read_region(kTagActNeuron, off_norm, n0.data(), n_bytes);
        e1.read_region(kTagActNeuron, off_norm, n1.data(), n_bytes);
        ASSERT_EQ(std::memcmp(h0.data(), h1.data(), n_bytes), 0);
        ASSERT_EQ(std::memcmp(n0.data(), n1.data(), n_bytes), 0);

        for (uint32_t m = 0; m < M; ++m) {
            double ss = 0.0;
            std::vector<float> href(H);
            for (uint32_t j = 0; j < H; ++j) {
                const size_t idx = static_cast<size_t>(m) * H + j;
                const float ar = bf16_to_f32(f32_to_bf16(bf16_to_f32(p0[idx]) + bf16_to_f32(p1[idx])));
                const uint16_t h_exp = f32_to_bf16(bf16_to_f32(hid[idx]) + ar);
                ASSERT_EQ(h0[idx], h_exp);
                href[j] = bf16_to_f32(h_exp);
                ss += static_cast<double>(href[j]) * static_cast<double>(href[j]);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
            for (uint32_t j = 0; j < H; ++j) {
                const size_t idx = static_cast<size_t>(m) * H + j;
                const float ref_n = href[j] * inv * w[j];
                const float got_n = bf16_to_f32(n0[idx]);
                ASSERT_TRUE(std::fabs(got_n - ref_n) <= 2e-2f * std::max(1.0f, std::fabs(ref_n)));
            }
        }
    }
}

// ============================================================================
// Unidirectional PP Stage Handoff (emit_c2c_send_recv_2chip): Decode + Multi-Chunk Prefill
// ============================================================================
TEST_CASE(c2c_send_recv_2chip_unidirectional_handoff) {
    // Test sizes covering:
    //  - 4096 B: 1-tok H=2048 MoE decode (Core 3 single-core fast path, zero GDMA barriers)
    //  - 16384 B: 1-tok 4*H=8192 HC decode (Core 3 single-core boundary)
    //  - 65536 B: 16-tok H=2048 small prefill (4-core parallel drain, single L2 tile)
    //  - 1052672 B (1028 KiB): 257-tok H=2048 prefill (3 tiles: 512K + 512K + 4K uneven tail L2 ping-pong!)
    const std::vector<uint32_t> test_bytes = {4096u, 16384u, 65536u, 1052672u};
    for (uint32_t nb : test_bytes) {
        const uint64_t src_off = 4096ULL;
        const uint64_t dst_off = 8192ULL; // intentionally distinct from src_off!
        const size_t region_sz = align_up_sz(static_cast<size_t>(dst_off) + nb + 8192ULL, 4096ULL);

        MultiCoreCmdBuffer cmd0(4, 0), cmd1(4, 0);
        uint16_t msg0 = 0x18u, msg1 = 0x18u;
        uint32_t seq0 = 0u, seq1 = 0u;
        emit_c2c_send_recv_2chip(cmd0, 0u, kTagActNeuron, src_off, kTagActNeuron, dst_off, nb, msg0, seq0, true);
        emit_c2c_send_recv_2chip(cmd1, 1u, kTagActNeuron, src_off, kTagActNeuron, dst_off, nb, msg1, seq1, true);
        cmd0.finalize();
        cmd1.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd0).ok);
        ASSERT_TRUE(verify_cmd_buffer(cmd1).ok);

        IsaEmulator e0, e1;
        e0.alloc_region(kTagActNeuron, region_sz);
        e1.alloc_region(kTagActNeuron, region_sz);

        std::vector<uint8_t> init0(region_sz, 0xA5u);
        std::vector<uint8_t> init1(region_sz, 0x5Au);
        std::vector<uint8_t> payload(nb);
        for (uint32_t i = 0; i < nb; ++i) {
            payload[i] = static_cast<uint8_t>((i * 37u + (nb & 0xFFu) + 11u) & 0xFFu);
        }
        std::memcpy(init0.data() + src_off, payload.data(), nb);
        e0.write_region(kTagActNeuron, 0, init0.data(), region_sz);
        e1.write_region(kTagActNeuron, 0, init1.data(), region_sz);

        auto res = IsaEmulator::execute_dual_rank_c2c(e0, e1, cmd0, cmd1);
        ASSERT_TRUE(res.ok);

        std::vector<uint8_t> got0(region_sz), got1(region_sz);
        e0.read_region(kTagActNeuron, 0, got0.data(), region_sz);
        e1.read_region(kTagActNeuron, 0, got1.data(), region_sz);

        // Rank 0 DDR must be completely untouched; Rank 1 receives bit-exact payload at dst_off
        // with surrounding guard bytes untouched!
        ASSERT_EQ(std::memcmp(got0.data(), init0.data(), region_sz), 0);
        ASSERT_EQ(std::memcmp(got1.data() + dst_off, payload.data(), nb), 0);
        for (size_t i = 0; i < dst_off; ++i) ASSERT_EQ(got1[i], 0x5Au);
        for (size_t i = dst_off + nb; i < region_sz; ++i) ASSERT_EQ(got1[i], 0x5Au);
    }
}

namespace {

// ============================================================================
// Quad-Rank 9-Engine Functional Simulator for Ring (Switch) & Cascade Topologies
// Strictly enforces physical edge adjacency:
//   - Ring:    only r -> (r + 1) % 4 transfers allowed
//   - Cascade: only 0<->1, 1<->2, 2<->3 transfers allowed (NEVER 3<->0!)
// ============================================================================
struct QuadRankC2cSim {
    struct Chip {
        std::vector<uint8_t> ddr;
        std::vector<uint8_t> l2_sram;
        std::array<std::vector<DecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<DecodedGdma>, kCoreNum> gdma;
        std::vector<DecodedCdma> cdma;
        std::array<size_t, kCoreNum> bdc_pc{};
        std::array<size_t, kCoreNum> gdma_pc{};
        size_t cdma_pc = 0;
        std::array<uint32_t, 512> total_sends{};
        std::array<std::array<uint32_t, 512>, kCoreNum * 2u + 1u> wait_round{};
    };

    std::array<Chip, 4> chips;
    std::array<bool, 4> cascade_expect_inner{};
    std::array<bool, 4> cascade_just_did_inner{};
    uint32_t butterfly_step = 0;
    C2cAllReduceAlgo algo = C2cAllReduceAlgo::Ring;
    uint32_t edge_transfers = 0;

    void init(size_t ddr_bytes, const std::array<MultiCoreCmdBuffer, 4>& cmds, C2cAllReduceAlgo mode) {
        algo = mode;
        edge_transfers = 0;
        cascade_expect_inner.fill(false);
        cascade_just_did_inner.fill(false);
        butterfly_step = 0;
        for (size_t r = 0; r < 4u; ++r) {
            chips[r].ddr.assign(ddr_bytes, 0);
            chips[r].l2_sram.assign(kL2SramSizeBytes, 0xCC);
            std::string err;
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                ASSERT_TRUE(decode_bdc_stream(cmds[r].core(c).bdc_data(), cmds[r].core(c).bdc_size(),
                                              chips[r].bdc[c], &err));
                ASSERT_TRUE(decode_gdma_stream(cmds[r].core(c).gdma_data(), cmds[r].core(c).gdma_size(),
                                               chips[r].gdma[c], &err));
            }
            ASSERT_TRUE(cmds[r].has_cdma());
            ASSERT_TRUE(decode_cdma_stream(cmds[r].cdma().data(), cmds[r].cdma().size(), chips[r].cdma, &err));
            chips[r].bdc_pc.fill(0);
            chips[r].gdma_pc.fill(0);
            chips[r].cdma_pc = 0;
            chips[r].total_sends.fill(0);
            for (auto& wr : chips[r].wait_round) wr.fill(0);
        }
    }

    static uint8_t* resolve_ptr(Chip& chip, uint64_t addr45, size_t n_bytes) {
        const uint8_t tag = extract_tag(addr45);
        if (tag == 0u) {
            ASSERT_TRUE(addr45 >= kL2SramBaseAddr);
            const size_t off = static_cast<size_t>(addr45 - kL2SramBaseAddr);
            ASSERT_TRUE(off + n_bytes <= chip.l2_sram.size());
            return chip.l2_sram.data() + off;
        }
        const size_t off = static_cast<size_t>(extract_offset(addr45));
        ASSERT_TRUE(off + n_bytes <= chip.ddr.size());
        return chip.ddr.data() + off;
    }

    void run() {
        while (true) {
            bool progressed = false;
            bool any_active = false;

            for (size_t r = 0; r < 4u; ++r) {
                auto& ch = chips[r];
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    if (ch.bdc_pc[c] < ch.bdc[c].size()) {
                        any_active = true;
                        const auto& b = ch.bdc[c][ch.bdc_pc[c]];
                        const uint32_t req_g =
                            (b.kind == BdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                        bool ready = (ch.gdma_pc[c] >= req_g);
                        if (ready && b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                            const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                            const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                            const uint32_t eng = c * 2u;
                            ready = (ch.total_sends[mid] >= (ch.wait_round[eng][mid] + 1u) * cnt);
                            if (ready) ch.wait_round[eng][mid]++;
                        } else if (ready && b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                            const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                            ch.total_sends[mid]++;
                        }
                        if (ready) {
                            ch.bdc_pc[c]++;
                            progressed = true;
                        }
                    }

                    if (ch.gdma_pc[c] < ch.gdma[c].size()) {
                        any_active = true;
                        const auto& g = ch.gdma[c][ch.gdma_pc[c]];
                        const uint32_t req_b =
                            (g.kind == GdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                        bool ready = (ch.bdc_pc[c] >= req_b);
                        if (ready && g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                            const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                            const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                            const uint32_t eng = c * 2u + 1u;
                            ready = (ch.total_sends[mid] >= (ch.wait_round[eng][mid] + 1u) * cnt);
                            if (ready) ch.wait_round[eng][mid]++;
                        } else if (ready && g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                            const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                            ch.total_sends[mid]++;
                        } else if (ready && g.kind == GdmaKind::General) {
                            const auto& d = g.general;
                            ASSERT_TRUE(d.src_data_format == DmaFormat::Bf16);
                            const size_t n_bytes = static_cast<size_t>(d.src_wsize) * sizeof(uint16_t);
                            const uint8_t* src = resolve_ptr(ch, d.src_addr, n_bytes);
                            uint8_t* dst = resolve_ptr(ch, d.dst_addr, n_bytes);
                            std::memcpy(dst, src, n_bytes);
                        }
                        if (ready) {
                            ch.gdma_pc[c]++;
                            progressed = true;
                        }
                    }
                }

                if (ch.cdma_pc < ch.cdma.size()) {
                    any_active = true;
                    const auto& cd = ch.cdma[ch.cdma_pc];
                    if (cd.kind == CdmaKind::Sys) {
                        bool ready = true;
                        if (cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg) {
                            const uint16_t mid = cd.sys.msg_id;
                            const uint32_t cnt = cd.sys.msg_cnt;
                            const uint32_t eng = kCoreNum * 2u;
                            ready = (ch.total_sends[mid] >= (ch.wait_round[eng][mid] + 1u) * cnt);
                            if (ready) ch.wait_round[eng][mid]++;
                        } else if (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) {
                            ch.total_sends[cd.sys.msg_id]++;
                        }
                        if (ready) {
                            ch.cdma_pc++;
                            progressed = true;
                        }
                    }
                }
            }

            auto at_send_recv = [&](size_t r) {
                return chips[r].cdma_pc + 1u < chips[r].cdma.size() &&
                       chips[r].cdma[chips[r].cdma_pc].kind == CdmaKind::Send &&
                       chips[r].cdma[chips[r].cdma_pc + 1u].kind == CdmaKind::Recv;
            };

            bool use_cascade_step = (algo == C2cAllReduceAlgo::Cascade);
            if (!use_cascade_step) {
                if (cascade_expect_inner[1] || cascade_expect_inner[2] ||
                    cascade_just_did_inner[1] || cascade_just_did_inner[2]) {
                    use_cascade_step = true;
                } else if (at_send_recv(0u) && at_send_recv(1u)) {
                    const auto& s0 = chips[0].cdma[chips[0].cdma_pc].send;
                    const auto& r0 = chips[0].cdma[chips[0].cdma_pc + 1u].recv;
                    const auto& r1 = chips[1].cdma[chips[1].cdma_pc + 1u].recv;
                    if (s0.n_elems < 4u && r0.reduce_op == CdmaReduceOp::Nop && r1.reduce_op == CdmaReduceOp::Add) {
                        use_cascade_step = true;
                    }
                }
            }

            if (!use_cascade_step) {
                // Switch Butterfly (identical src_addr & n_elems across all 4 ranks -> XOR pair)
                // or Ring (distinct slice offsets -> r -> (r+1)%4).
                bool all_ready = true;
                for (size_t r = 0; r < 4u; ++r) {
                    if (!at_send_recv(r)) {
                        all_ready = false;
                        break;
                    }
                }
                if (all_ready) {
                    bool is_butterfly = true;
                    const auto& s0 = chips[0].cdma[chips[0].cdma_pc].send;
                    for (size_t r = 1u; r < 4u; ++r) {
                        const auto& sr = chips[r].cdma[chips[r].cdma_pc].send;
                        if (sr.src_addr != s0.src_addr || sr.n_elems != s0.n_elems) {
                            is_butterfly = false;
                            break;
                        }
                    }
                    std::array<std::vector<uint16_t>, 4> txs;
                    for (size_t r = 0; r < 4u; ++r) {
                        const auto& s = chips[r].cdma[chips[r].cdma_pc].send;
                        ASSERT_TRUE(s.src_data_format == DmaFormat::Bf16);
                        txs[r].resize(s.n_elems);
                        std::memcpy(txs[r].data(), resolve_ptr(chips[r], s.src_addr, s.n_elems * 2u),
                                    s.n_elems * 2u);
                    }
                    const size_t xor_mask = (butterfly_step & 1u) ? 2u : 1u;
                    for (size_t r = 0; r < 4u; ++r) {
                        const size_t dst_r = is_butterfly ? (r ^ xor_mask) : ((r + 1u) & 3u);
                        const auto& rc = chips[dst_r].cdma[chips[dst_r].cdma_pc + 1u].recv;
                        ASSERT_EQ(txs[r].size(), rc.n_elems);
                        ASSERT_TRUE(rc.dst_data_format == DmaFormat::Bf16);
                        auto* dst_p = reinterpret_cast<uint16_t*>(
                            resolve_ptr(chips[dst_r], rc.dst_addr, rc.n_elems * 2u));
                        if (rc.reduce_op == CdmaReduceOp::Add) {
                            for (size_t i = 0; i < rc.n_elems; ++i) {
                                dst_p[i] = f32_to_bf16(bf16_to_f32(dst_p[i]) + bf16_to_f32(txs[r][i]));
                            }
                        } else {
                            ASSERT_TRUE(rc.reduce_op == CdmaReduceOp::Nop);
                            std::memcpy(dst_p, txs[r].data(), rc.n_elems * 2u);
                        }
                        ++edge_transfers;
                    }
                    if (is_butterfly) ++butterfly_step;
                    for (size_t r = 0; r < 4u; ++r) chips[r].cdma_pc += 2u;
                    progressed = true;
                }
            } else {
                // Cascade: strictly adjacent symmetric paired (Send, Recv) links (0<->1, 1<->2, 2<->3);
                // ZERO 3<->0 link exists! Supports 3-stage, Block-Pipelined (2N+1), Broadcast, and AllGather.
                auto exec_bidir_pair = [&](size_t a, size_t b) {
                    const auto& sa = chips[a].cdma[chips[a].cdma_pc].send;
                    const auto& ra = chips[a].cdma[chips[a].cdma_pc + 1u].recv;
                    const auto& sb = chips[b].cdma[chips[b].cdma_pc].send;
                    const auto& rb = chips[b].cdma[chips[b].cdma_pc + 1u].recv;
                    ASSERT_EQ(sa.n_elems, rb.n_elems);
                    ASSERT_EQ(sb.n_elems, ra.n_elems);
                    ASSERT_TRUE(sa.src_data_format == DmaFormat::Bf16);
                    ASSERT_TRUE(sb.src_data_format == DmaFormat::Bf16);
                    ASSERT_TRUE(ra.dst_data_format == DmaFormat::Bf16);
                    ASSERT_TRUE(rb.dst_data_format == DmaFormat::Bf16);
                    std::vector<uint16_t> txa(sa.n_elems), txb(sb.n_elems);
                    std::memcpy(txa.data(), resolve_ptr(chips[a], sa.src_addr, sa.n_elems * 2u), sa.n_elems * 2u);
                    std::memcpy(txb.data(), resolve_ptr(chips[b], sb.src_addr, sb.n_elems * 2u), sb.n_elems * 2u);
                    auto apply = [](uint16_t* dst, const std::vector<uint16_t>& tx, CdmaReduceOp op) {
                        if (op == CdmaReduceOp::Add) {
                            for (size_t i = 0; i < tx.size(); ++i) {
                                dst[i] = f32_to_bf16(bf16_to_f32(dst[i]) + bf16_to_f32(tx[i]));
                            }
                        } else {
                            ASSERT_TRUE(op == CdmaReduceOp::Nop);
                            std::memcpy(dst, tx.data(), tx.size() * 2u);
                        }
                    };
                    apply(reinterpret_cast<uint16_t*>(resolve_ptr(chips[a], ra.dst_addr, ra.n_elems * 2u)),
                          txb, ra.reduce_op);
                    apply(reinterpret_cast<uint16_t*>(resolve_ptr(chips[b], rb.dst_addr, rb.n_elems * 2u)),
                          txa, rb.reduce_op);
                    chips[a].cdma_pc += 2u;
                    chips[b].cdma_pc += 2u;
                    edge_transfers += 2u;
                    progressed = true;
                };

                if (at_send_recv(0u) && at_send_recv(1u) && !cascade_expect_inner[1]) {
                    const bool inner_add = (chips[1].cdma[chips[1].cdma_pc + 1u].recv.reduce_op == CdmaReduceOp::Add);
                    exec_bidir_pair(0u, 1u);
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
                    const bool inner_add = (chips[2].cdma[chips[2].cdma_pc + 1u].recv.reduce_op == CdmaReduceOp::Add);
                    exec_bidir_pair(2u, 3u);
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
                    exec_bidir_pair(1u, 2u);
                    cascade_expect_inner[1] = false;
                    cascade_expect_inner[2] = false;
                    cascade_just_did_inner[1] = true;
                    cascade_just_did_inner[2] = true;
                }
            }

            if (!any_active) break;
            ASSERT_TRUE(progressed);
        }
    }
};

} // namespace

// ============================================================================
// 4-Chip Ring (PCIe Switch / Ring) Functional Simulation
// ============================================================================
TEST_CASE(c2c_allreduce_4chip_ring_functional_sim) {
    // Sizes cover: Switch 2-step Butterfly (<= 16384 BF16 = 32 KiB, including 1/3/17/2560/5120/16384)
    // and large-packet 6-step Ring with 512 KiB x 2 L2 SRAM ping-pong (> 32 KiB: 32768/600000/1100000).
    const std::vector<uint32_t> test_sizes = {1u, 3u, 4u, 16u, 17u, 2560u, 5120u, 16384u, 32768u, 600000u, 1100000u};
    for (uint32_t n_elems : test_sizes) {
        const uint64_t src_off = 4096ULL;
        const uint64_t dst2_off = align_up_sz(src_off + static_cast<uint64_t>(n_elems) * 2ULL + 4096ULL, 4096ULL);
        std::array<MultiCoreCmdBuffer, 4> cmds = {
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
        };
        for (uint32_t r = 0; r < 4u; ++r) {
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            emit_c2c_allreduce_4chip(cmds[r], r, C2cAllReduceAlgo::Ring, kTagActNeuron,
                                     src_off, src_off, n_elems, msg, seq);
            ASSERT_EQ(cmds[r].cdma().cmd_count(),
                      c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Ring, r, n_elems));
            emit_c2c_allreduce_4chip(cmds[r], r, C2cAllReduceAlgo::Ring, kTagActNeuron,
                                     src_off, dst2_off, n_elems, msg, seq);
            cmds[r].finalize();
            std::vector<TensorBinding> binds = {{0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0}};
            VerifyOptions vopts;
            vopts.strict_bindings = true;
            VerifyReport rep = verify_cmd_buffer(cmds[r], binds, vopts);
            ASSERT_TRUE(rep.ok);
            ASSERT_TRUE(rep.total_cdma_cmds > 0u);
        }

        const size_t ddr_sz = static_cast<size_t>(dst2_off) + static_cast<size_t>(n_elems) * 2u + 4096u;
        QuadRankC2cSim sim;
        sim.init(ddr_sz, cmds, C2cAllReduceAlgo::Ring);

        std::array<std::vector<uint16_t>, 4> inputs;
        for (size_t r = 0; r < 4u; ++r) {
            inputs[r].resize(n_elems);
            for (uint32_t i = 0; i < n_elems; ++i) {
                const float v = static_cast<float>((static_cast<int>((i * (r + 3u) + r * 11u) % 63u) - 31)) * 0.125f;
                inputs[r][i] = f32_to_bf16(v);
            }
            std::memcpy(sim.chips[r].ddr.data() + src_off, inputs[r].data(), n_elems * sizeof(uint16_t));
        }

        sim.run();
        ASSERT_TRUE(sim.edge_transfers > 0u);

        // Verify all 4 ranks agree identically with reference sum (within 1 ULP BF16 rounding tolerance
        // for different reduction orders; all 4 ranks must be bit-exact with each other!).
        for (size_t r = 1; r < 4u; ++r) {
            ASSERT_EQ(std::memcmp(sim.chips[0].ddr.data() + src_off,
                                  sim.chips[r].ddr.data() + src_off, n_elems * sizeof(uint16_t)), 0);
            ASSERT_EQ(std::memcmp(sim.chips[0].ddr.data() + dst2_off,
                                  sim.chips[r].ddr.data() + dst2_off, n_elems * sizeof(uint16_t)), 0);
        }
        const auto* out1 = reinterpret_cast<const uint16_t*>(sim.chips[0].ddr.data() + src_off);
        const auto* out2 = reinterpret_cast<const uint16_t*>(sim.chips[0].ddr.data() + dst2_off);
        for (uint32_t i = 0; i < n_elems; ++i) {
            const float ref1 = bf16_to_f32(inputs[0][i]) + bf16_to_f32(inputs[1][i]) +
                               bf16_to_f32(inputs[2][i]) + bf16_to_f32(inputs[3][i]);
            const float got1 = bf16_to_f32(out1[i]);
            ASSERT_TRUE(std::fabs(got1 - ref1) <= 2e-2f * std::max(1.0f, std::fabs(ref1)));
            const float ref2 = 4.0f * got1;
            const float got2 = bf16_to_f32(out2[i]);
            ASSERT_TRUE(std::fabs(got2 - ref2) <= 2e-2f * std::max(1.0f, std::fabs(ref2)));
        }
    }
}

// ============================================================================
// 4-Chip Cascade (0<->1<->2<->3, ZERO 3<->0 Link) Functional Simulation
// ============================================================================
TEST_CASE(c2c_allreduce_4chip_cascade_functional_sim) {
    // Covers small L2-resident 3-stage (<= 32 KiB) AND full-duplex Block-Pipelined Cascade (> 32 KiB),
    // including uneven tail chunks (e.g. 300000) and multi-MiB Prefill tensors (1100000).
    const std::vector<uint32_t> test_sizes = {1u, 3u, 16u, 2560u, 16384u, 32768u, 65536u, 300000u, 1100000u};
    for (uint32_t n_elems : test_sizes) {
        const uint64_t src_off = 4096ULL;
        const uint64_t dst_off = align_up_sz(src_off + static_cast<uint64_t>(n_elems) * 2ULL + 4096ULL, 4096ULL);
        std::array<MultiCoreCmdBuffer, 4> cmds = {
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
        };
        for (uint32_t r = 0; r < 4u; ++r) {
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            emit_c2c_allreduce_4chip(cmds[r], r, C2cAllReduceAlgo::Cascade, kTagActNeuron,
                                     src_off, dst_off, n_elems, msg, seq);
            ASSERT_EQ(cmds[r].cdma().cmd_count(),
                      c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Cascade, r, n_elems));
            cmds[r].finalize();
            std::vector<TensorBinding> binds = {{0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0}};
            VerifyOptions vopts;
            vopts.strict_bindings = true;
            VerifyReport rep = verify_cmd_buffer(cmds[r], binds, vopts);
            ASSERT_TRUE(rep.ok);
            ASSERT_TRUE(rep.total_cdma_cmds > 0u);
        }

        const size_t ddr_sz = static_cast<size_t>(dst_off) + static_cast<size_t>(n_elems) * 2u + 4096u;
        QuadRankC2cSim sim;
        sim.init(ddr_sz, cmds, C2cAllReduceAlgo::Cascade);

        std::array<std::vector<uint16_t>, 4> inputs;
        for (size_t r = 0; r < 4u; ++r) {
            inputs[r].resize(n_elems);
            for (uint32_t i = 0; i < n_elems; ++i) {
                const float v = static_cast<float>((static_cast<int>((i * (r + 5u) + r * 7u) % 59u) - 29)) * 0.25f;
                inputs[r][i] = f32_to_bf16(v);
            }
            std::memcpy(sim.chips[r].ddr.data() + src_off, inputs[r].data(), n_elems * sizeof(uint16_t));
        }

        sim.run();
        ASSERT_TRUE(sim.edge_transfers >= 6u); // 2 (Stage 0) + 2 (Stage 1) + 2 (Stage 2) per tile

        // Bit-exact verification of symmetric tree sum: (a0 + a1) + (a2 + a3) on all 4 ranks!
        for (size_t r = 0; r < 4u; ++r) {
            const auto* out = reinterpret_cast<const uint16_t*>(sim.chips[r].ddr.data() + dst_off);
            for (uint32_t i = 0; i < n_elems; ++i) {
                const uint16_t s01 = f32_to_bf16(bf16_to_f32(inputs[0][i]) + bf16_to_f32(inputs[1][i]));
                const uint16_t s23 = f32_to_bf16(bf16_to_f32(inputs[2][i]) + bf16_to_f32(inputs[3][i]));
                const uint16_t exp = f32_to_bf16(bf16_to_f32(s01) + bf16_to_f32(s23));
                ASSERT_EQ(out[i], exp);
            }
        }
    }
}

// ============================================================================
// N-Chip Dispatcher Regression & Validation
// ============================================================================
TEST_CASE(c2c_allreduce_nchip_dispatch_and_validation) {
    // 1. N=2 delegates verbatim to emit_c2c_allreduce_bf16_2chip (zero regression!)
    MultiCoreCmdBuffer c_ref(4, 0), c_new(4, 0);
    uint16_t m0 = 0x18u, m1 = 0x18u;
    uint32_t s0 = 0u, s1 = 0u;
    emit_c2c_allreduce_bf16_2chip(c_ref, kTagActNeuron, 4096ULL, 4096ULL, 2560u, m0, s0);
    emit_c2c_allreduce_bf16_nchip(c_new, 2u, 0u, C2cTopologyKind::DualDirect,
                                  kTagActNeuron, 4096ULL, 4096ULL, 2560u, m1, s1);
    c_ref.finalize();
    c_new.finalize();
    ASSERT_EQ(m0, m1);
    ASSERT_EQ(s0, s1);
    ASSERT_EQ(c_ref.cdma().size(), c_new.cdma().size());
    ASSERT_EQ(std::memcmp(c_ref.cdma().data(), c_new.cdma().data(), c_ref.cdma().size()), 0);
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_EQ(c_ref.core(c).gdma_size(), c_new.core(c).gdma_size());
        ASSERT_EQ(std::memcmp(c_ref.core(c).gdma_data(), c_new.core(c).gdma_data(), c_ref.core(c).gdma_size()), 0);
    }

    // 2. N=4 dispatches QuadSwitch -> Butterfly (<= 32 KiB) / Ring (> 32 KiB) vs QuadCascade -> Cascade
    {
        MultiCoreCmdBuffer c_sw(4, 0), c_cas_inner(4, 0);
        uint16_t ms = 0x18u, mc = 0x18u;
        uint32_t ss = 0u, sc = 0u;
        emit_c2c_allreduce_bf16_nchip(c_sw, 4u, 1u, C2cTopologyKind::QuadSwitch,
                                      kTagActNeuron, 4096ULL, 4096ULL, 2560u, ms, ss);
        emit_c2c_allreduce_bf16_nchip(c_cas_inner, 4u, 1u, C2cTopologyKind::QuadCascade,
                                      kTagActNeuron, 4096ULL, 4096ULL, 2560u, mc, sc);
        c_sw.finalize();
        c_cas_inner.finalize();
        // Switch 2-step Butterfly emits 20 CDMA cmds (+1 End after finalize = 21),
        // 3x fewer than 6-step Ring (60) and < Cascade inner's 30 (+1 End = 31)!
        ASSERT_EQ(c_sw.cdma().cmd_count(), 21u);
        ASSERT_EQ(c_cas_inner.cdma().cmd_count(), 31u);
        ASSERT_TRUE(c_sw.cdma().cmd_count() < c_cas_inner.cdma().cmd_count());
    }
    {
        MultiCoreCmdBuffer c_sw_lg(4, 0), c_cas_edge_lg(4, 0);
        uint16_t ms = 0x18u, mc = 0x18u;
        uint32_t ss = 0u, sc = 0u;
        emit_c2c_allreduce_bf16_nchip(c_sw_lg, 4u, 0u, C2cTopologyKind::QuadSwitch,
                                      kTagActNeuron, 4096ULL, 4096ULL, 32768u, ms, ss);
        emit_c2c_allreduce_bf16_nchip(c_cas_edge_lg, 4u, 0u, C2cTopologyKind::QuadCascade,
                                      kTagActNeuron, 4096ULL, 4096ULL, 32768u, mc, sc);
        c_sw_lg.finalize();
        c_cas_edge_lg.finalize();
        // Large packet (> 32 KiB): Switch uses 6-step Ring (60 + 1 End) vs Cascade edge's N+1 rounds (30 + 1 End)
        ASSERT_EQ(c_sw_lg.cdma().cmd_count(), 61u);
        ASSERT_EQ(c_cas_edge_lg.cdma().cmd_count(), 31u);
    }

    // 3. Invalid n_ranks or rank throws std::invalid_argument
    for (size_t bad_n : {0u, 1u, 3u, 8u}) {
        MultiCoreCmdBuffer cb(4, 0);
        uint16_t mb = 0x18u;
        uint32_t sb = 0u;
        bool threw = false;
        try {
            emit_c2c_allreduce_bf16_nchip(cb, bad_n, 0u, C2cTopologyKind::QuadSwitch,
                                          kTagActNeuron, 4096ULL, 4096ULL, 64u, mb, sb);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ASSERT_TRUE(threw);
    }
    {
        MultiCoreCmdBuffer cb(4, 0);
        uint16_t mb = 0x18u;
        uint32_t sb = 0u;
        bool threw = false;
        try {
            emit_c2c_allreduce_4chip(cb, 4u, C2cAllReduceAlgo::Ring, kTagActNeuron,
                                     4096ULL, 4096ULL, 64u, mb, sb);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ASSERT_TRUE(threw);
    }
}

// ============================================================================
// Calibrated Hardware Profile (sim/hw_profile.hpp) Verification Across 6 Topologies
// ============================================================================
TEST_CASE(sim_hw_profile_6_topologies_and_curves) {
    using namespace cv84x6::sim;

    static_assert(sizeof(HwC2cPortInfoV2) == sizeof(C2cPortInfoV2Abi),
                  "HwC2cPortInfoV2 must match runtime C2cPortInfoV2Abi");

    const std::array<HwTopologyKind, 6> all_topos = {
        HwTopologyKind::SingleSoc,
        HwTopologyKind::SingleEp,
        HwTopologyKind::DualC2c,
        HwTopologyKind::DualPcie,
        HwTopologyKind::QuadPcieSw,
        HwTopologyKind::QuadPcieCascade,
    };

    for (HwTopologyKind tk : all_topos) {
        const HwProfile p = get_hw_profile(tk);
        const char* nm = p.name;
        ASSERT_TRUE(nm != nullptr && nm[0] != '\0');
        HwTopologyKind parsed = HwTopologyKind::SingleSoc;
        ASSERT_TRUE(parse_hw_topology_kind(nm, parsed));
        ASSERT_TRUE(parsed == tk);
        ASSERT_TRUE(p.n_chips == 1u || p.n_chips == 2u || p.n_chips == 4u);
        ASSERT_TRUE(p.tiu.tpu_clk_ghz > 0.5 && p.tiu.mm2_bf16_peak_mac_per_cyc_core > 2000.0);
        ASSERT_TRUE(p.host_for_chip(0u).msgsync_all_cores_ns > 10.0 &&
                    p.host_for_chip(0u).msgsync_all_cores_ns < 100.0);
        ASSERT_TRUE(p.mem_for_chip(0u).effective_ddr_bw_gbs(64u << 20, 4u, false) >
                    p.mem_for_chip(0u).effective_ddr_bw_gbs(64u << 20, 1u, false));
        ASSERT_TRUE(p.mem_for_chip(0u).l2_to_l2_gbs >
                    p.mem_for_chip(0u).effective_ddr_bw_gbs(64u << 20, 4u, false));
    }

    const HwProfile soc = get_hw_profile(HwTopologyKind::SingleSoc);
    const HwProfile ep = get_hw_profile(HwTopologyKind::SingleEp);
    const HwProfile dc2c = get_hw_profile(HwTopologyKind::DualC2c);
    const HwProfile dpcie = get_hw_profile(HwTopologyKind::DualPcie);
    const HwProfile qsw = get_hw_profile(HwTopologyKind::QuadPcieSw);
    const HwProfile qcas = get_hw_profile(HwTopologyKind::QuadPcieCascade);

    // Physical inequalities from real-silicon microbenchmarks
    ASSERT_TRUE(ep.host_for_chip(0u).launch_rtt_4c_us > soc.host_for_chip(0u).launch_rtt_4c_us);
    ASSERT_TRUE(soc.mem_for_chip(0u).effective_ddr_bw_gbs(64u << 20, 4u, false) >
                ep.mem_for_chip(0u).effective_ddr_bw_gbs(64u << 20, 4u, false));
    ASSERT_TRUE(dc2c.interconnect.estimate_c2c_allreduce_us(512u << 10) <
                dpcie.interconnect.estimate_host_allreduce_us(512u << 10));
    ASSERT_TRUE(qsw.interconnect.estimate_c2c_allreduce_us(2u << 20) <
                qcas.interconnect.estimate_c2c_allreduce_us(2u << 20));
    ASSERT_EQ(qsw.interconnect.max_hops, 1u);
    ASSERT_EQ(qcas.interconnect.max_hops, 3u);
    ASSERT_EQ(qsw.interconnect.hop_matrix[0][3], 1u);
    ASSERT_EQ(qcas.interconnect.hop_matrix[0][3], 3u);

    // Cross-check sim/hw_profile.hpp 4x4 matrices directly against runtime analyze_c2c_topology_matrix!
    const auto sw_mat = build_quad_pcie_sw_topology_matrix();
    const auto sw_st = analyze_c2c_topology_matrix(
        reinterpret_cast<const C2cPortInfoV2Abi*>(sw_mat.data()), 4u, {0, 1, 2, 3});
    ASSERT_TRUE(sw_st.available);
    ASSERT_TRUE(sw_st.topology_kind == C2cTopologyKind::QuadSwitch);
    ASSERT_EQ(sw_st.max_hops, 1u);
    ASSERT_EQ(sw_st.direct_link_count, 12u);

    const auto cas_mat = build_quad_pcie_cascade_topology_matrix();
    const auto cas_st = analyze_c2c_topology_matrix(
        reinterpret_cast<const C2cPortInfoV2Abi*>(cas_mat.data()), 4u, {0, 1, 2, 3});
    ASSERT_TRUE(cas_st.available);
    ASSERT_TRUE(cas_st.topology_kind == C2cTopologyKind::QuadCascade);
    ASSERT_EQ(cas_st.max_hops, 3u);
    ASSERT_EQ(cas_st.hop_matrix[0][3], 3u);
    ASSERT_EQ(cas_st.direct_link_count, 6u);
}

// ============================================================================
// 4-Chip Broadcast, AllGather, and Ablation Toggle Functional Verification
// ============================================================================
TEST_CASE(c2c_4chip_bcast_allgather_and_ablation_sim) {
    // 1. 4-Chip Broadcast across Switch (Butterfly) & Cascade (3-stage), small & multi-core (>16 KiB)
    for (C2cTopologyKind topo : {C2cTopologyKind::QuadSwitch, C2cTopologyKind::QuadCascade}) {
        const C2cAllReduceAlgo sim_algo = (topo == C2cTopologyKind::QuadCascade)
                                              ? C2cAllReduceAlgo::Cascade
                                              : C2cAllReduceAlgo::Ring;
        for (uint32_t n_bytes : {4096u, 65536u}) {
            const uint64_t off = 4096ULL;
            std::array<MultiCoreCmdBuffer, 4> cmds = {
                MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
                MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
            };
            for (uint32_t r = 0; r < 4u; ++r) {
                uint16_t msg = 0x18u;
                uint32_t seq = 0u;
                emit_c2c_broadcast_nchip(cmds[r], 4u, r, topo, kTagActNeuron, off, n_bytes, msg, seq);
                cmds[r].finalize();
                std::vector<TensorBinding> binds = {{0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0}};
                VerifyOptions vopts;
                vopts.strict_bindings = true;
                ASSERT_TRUE(verify_cmd_buffer(cmds[r], binds, vopts).ok);
            }
            QuadRankC2cSim sim;
            sim.init(off + n_bytes + 4096u, cmds, sim_algo);
            std::vector<uint8_t> payload(n_bytes);
            for (uint32_t i = 0; i < n_bytes; ++i) payload[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
            std::memcpy(sim.chips[0].ddr.data() + off, payload.data(), n_bytes);
            for (size_t r = 1u; r < 4u; ++r) {
                std::memset(sim.chips[r].ddr.data() + off, static_cast<int>(0xA0u + r), n_bytes);
            }
            sim.run();
            for (size_t r = 0u; r < 4u; ++r) {
                ASSERT_EQ(std::memcmp(sim.chips[r].ddr.data() + off, payload.data(), n_bytes), 0);
            }
        }
    }

    // 2. 4-Chip FP32 AllGather (Sharded Router E=64 & E=256) across Switch Ring & Cascade 3-stage
    for (C2cTopologyKind topo : {C2cTopologyKind::QuadSwitch, C2cTopologyKind::QuadCascade}) {
        const C2cAllReduceAlgo sim_algo = (topo == C2cTopologyKind::QuadCascade)
                                              ? C2cAllReduceAlgo::Cascade
                                              : C2cAllReduceAlgo::Ring;
        for (uint32_t shard_elems : {16u, 64u}) {
            const uint64_t off = 4096ULL;
            const uint32_t shard_bytes = shard_elems * sizeof(float);
            std::array<MultiCoreCmdBuffer, 4> cmds = {
                MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
                MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
            };
            for (uint32_t r = 0; r < 4u; ++r) {
                uint16_t msg = 0x18u;
                uint32_t seq = 0u;
                emit_c2c_allgather_f32_nchip(cmds[r], 4u, r, topo, kTagActNeuron, off, shard_elems, msg, seq);
                cmds[r].finalize();
                std::vector<TensorBinding> binds = {{0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0}};
                VerifyOptions vopts;
                vopts.strict_bindings = true;
                ASSERT_TRUE(verify_cmd_buffer(cmds[r], binds, vopts).ok);
            }
            QuadRankC2cSim sim;
            sim.init(off + 4u * shard_bytes + 4096u, cmds, sim_algo);
            std::vector<float> expected(4u * shard_elems);
            for (uint32_t r = 0; r < 4u; ++r) {
                std::vector<float> local(shard_elems);
                for (uint32_t i = 0; i < shard_elems; ++i) {
                    const float v = static_cast<float>(r * 100u + i) * 0.25f - 12.5f;
                    local[i] = v;
                    expected[r * shard_elems + i] = v;
                }
                std::memcpy(sim.chips[r].ddr.data() + off + r * shard_bytes, local.data(), shard_bytes);
            }
            sim.run();
            for (size_t r = 0u; r < 4u; ++r) {
                ASSERT_EQ(std::memcmp(sim.chips[r].ddr.data() + off, expected.data(), 4u * shard_bytes), 0);
            }
        }
    }

    // 3. Ablation toggles: CV84X6_NO_C2C_BUTTERFLY=1 and CV84X6_NO_C2C_CASCADE_PIPE=1 preserve exactness
    struct EnvGuard {
        const char* k;
        explicit EnvGuard(const char* name) : k(name) { ::setenv(k, "1", 1); }
        ~EnvGuard() { ::unsetenv(k); }
    };
    {
        EnvGuard g("CV84X6_NO_C2C_BUTTERFLY");
        ASSERT_EQ(c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Ring, 0u, 2560u), 60u);
        std::array<MultiCoreCmdBuffer, 4> cmds = {
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
        };
        for (uint32_t r = 0; r < 4u; ++r) {
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            emit_c2c_allreduce_4chip(cmds[r], r, C2cAllReduceAlgo::Ring, kTagActNeuron,
                                     4096ULL, 4096ULL, 2560u, msg, seq);
            ASSERT_EQ(cmds[r].cdma().cmd_count(), 60u);
            cmds[r].finalize();
        }
        QuadRankC2cSim sim;
        sim.init(4096u + 2560u * 2u + 4096u, cmds, C2cAllReduceAlgo::Ring);
        for (size_t r = 0; r < 4u; ++r) {
            auto* p = reinterpret_cast<uint16_t*>(sim.chips[r].ddr.data() + 4096u);
            for (uint32_t i = 0; i < 2560u; ++i) p[i] = f32_to_bf16(static_cast<float>(r + 1u));
        }
        sim.run();
        for (size_t r = 0; r < 4u; ++r) {
            const auto* p = reinterpret_cast<const uint16_t*>(sim.chips[r].ddr.data() + 4096u);
            ASSERT_EQ(p[0], f32_to_bf16(10.0f));
            ASSERT_EQ(p[2559], f32_to_bf16(10.0f));
        }
    }
    {
        EnvGuard g("CV84X6_NO_C2C_CASCADE_PIPE");
        ASSERT_EQ(c2c_allreduce_4chip_cdma_cmds(C2cAllReduceAlgo::Cascade, 1u, 65536u), 30u);
        std::array<MultiCoreCmdBuffer, 4> cmds = {
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
        };
        for (uint32_t r = 0; r < 4u; ++r) {
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            emit_c2c_allreduce_4chip(cmds[r], r, C2cAllReduceAlgo::Cascade, kTagActNeuron,
                                     4096ULL, 4096ULL, 65536u, msg, seq);
            cmds[r].finalize();
        }
        QuadRankC2cSim sim;
        sim.init(4096u + 65536u * 2u + 4096u, cmds, C2cAllReduceAlgo::Cascade);
        for (size_t r = 0; r < 4u; ++r) {
            auto* p = reinterpret_cast<uint16_t*>(sim.chips[r].ddr.data() + 4096u);
            for (uint32_t i = 0; i < 65536u; ++i) p[i] = f32_to_bf16(static_cast<float>(r + 1u));
        }
        sim.run();
        for (size_t r = 0; r < 4u; ++r) {
            const auto* p = reinterpret_cast<const uint16_t*>(sim.chips[r].ddr.data() + 4096u);
            ASSERT_EQ(p[0], f32_to_bf16(10.0f));
            ASSERT_EQ(p[65535], f32_to_bf16(10.0f));
        }
    }
}

// ============================================================================
// W5-g32 & W6-g16 Sub-Superblock (K = 128, 256, 384, 512) ISA Emulator Parity
// ============================================================================
TEST_CASE(w5_w6_subblock_k128_isa_emulator_parity) {
    for (uint32_t bits : {5u, 6u}) {
        for (uint32_t K : {128u, 256u, 384u, 512u}) {
            for (uint32_t M : {1u, 16u}) {
                const uint32_t N = 128u; // 32 cols/core (tests tn > 16 EU-aligned hi_cstr too!)
                Dq2PackedWeight pw;
                pw.N = N;
                pw.K = K;
                pw.group_size = 32u;
                pw.weight_bits = bits;
                const uint32_t ng = K / 32u;
                const size_t p0_row = K / 2u;
                const size_t p1_row = (bits == 5u) ? (K / 8u) : (K / 4u);
                pw.weights.assign(static_cast<size_t>(N) * (p0_row + p1_row), 0u);
                pw.scale_zp.resize(static_cast<size_t>(N) * ng * 2u);

                // Populate deterministic split-plane weights + scale/zp directly matching repack format
                uint8_t* p0_base = pw.weights.data();
                uint8_t* p1_base = pw.weights.data() + static_cast<size_t>(N) * p0_row;
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t g = 0; g < ng; ++g) {
                        const float sc = 0.03125f * static_cast<float>(1u + ((n * 7u + g * 3u) % 7u));
                        const float zp = (bits == 5u)
                                             ? (0.0625f * static_cast<float>((n + g * 5u) % 11u))
                                             : 0.0f;
                        pw.scale_zp[(static_cast<size_t>(n) * ng + g) * 2u + 0u] = f32_to_bf16(sc);
                        pw.scale_zp[(static_cast<size_t>(n) * ng + g) * 2u + 1u] = f32_to_bf16(zp);
                    }
                    uint8_t* w0 = p0_base + static_cast<size_t>(n) * p0_row;
                    uint8_t* w1 = p1_base + static_cast<size_t>(n) * p1_row;
                    for (size_t i = 0; i < p0_row; ++i) {
                        w0[i] = static_cast<uint8_t>((n * 29u + i * 17u + 3u) & 0xFFu);
                    }
                    for (size_t i = 0; i < p1_row; ++i) {
                        w1[i] = static_cast<uint8_t>((n * 13u + i * 23u + 7u) & 0xFFu);
                    }
                }

                const std::vector<float> w_ref = simulate_dq2_to_f32(pw);
                ASSERT_EQ(w_ref.size(), static_cast<size_t>(N) * K);

                std::vector<uint16_t> x_bf16(static_cast<size_t>(M) * K);
                for (size_t i = 0; i < x_bf16.size(); ++i) {
                    const float v = static_cast<float>(static_cast<int>((i * 19u + 5u) % 41u) - 20) * 0.0625f;
                    x_bf16[i] = f32_to_bf16(v);
                }

                Dq2MatMulConfig cfg;
                cfg.M = M;
                cfg.K = K;
                cfg.N = N;
                cfg.group_size = 32u;
                cfg.weight_bits = bits;
                constexpr uint8_t kTagScale = 6u;
                cfg.tag_input = kTagActNeuron;
                cfg.tag_output = kTagActNeuron;
                cfg.tag_weight = kTagCoeff;
                cfg.tag_scale_zp = kTagScale;
                cfg.offset_input = 0ULL;
                cfg.offset_output = align_up_sz(static_cast<uint64_t>(M) * K * 2ULL, 4096ULL);
                MultiCoreCmdBuffer cmd = jit_dq2_matmul_4core(cfg);

                std::vector<TensorBinding> binds = {
                    {0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0},
                    {0x200000000ULL, make_tagged_addr(kTagCoeff, 0), 0},
                    {0x300000000ULL, make_tagged_addr(kTagScale, 0), 0},
                };
                VerifyOptions vopts;
                vopts.strict_bindings = true;
                ASSERT_TRUE(verify_cmd_buffer(cmd, binds, vopts).ok);

                IsaEmulator emu;
                const size_t act_bytes = static_cast<size_t>(cfg.offset_output) + static_cast<size_t>(M) * N * 2u + 4096u;
                emu.alloc_region(kTagActNeuron, act_bytes, true, true);
                emu.alloc_region(kTagCoeff, pw.weights.size() + 4096u, false, true);
                emu.alloc_region(kTagScale, pw.scale_zp.size() * 2u + 4096u, false, true);
                emu.write_region(kTagActNeuron, cfg.offset_input, x_bf16.data(), x_bf16.size() * 2u);
                emu.write_region(kTagCoeff, 0ULL, pw.weights.data(), pw.weights.size());
                emu.write_region(kTagScale, 0ULL, pw.scale_zp.data(), pw.scale_zp.size() * 2u);

                EmuResult er = emu.execute(cmd, /*poison_lmem=*/true);
                ASSERT_TRUE(er.ok);

                std::vector<uint16_t> y_got(static_cast<size_t>(M) * N);
                emu.read_region(kTagActNeuron, cfg.offset_output, y_got.data(), y_got.size() * 2u);
                for (uint32_t m = 0; m < M; ++m) {
                    for (uint32_t n = 0; n < N; ++n) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < K; ++k) {
                            acc += static_cast<double>(bf16_to_f32(x_bf16[static_cast<size_t>(m) * K + k])) *
                                   static_cast<double>(w_ref[static_cast<size_t>(n) * K + k]);
                        }
                        const float got = bf16_to_f32(y_got[static_cast<size_t>(m) * N + n]);
                        const float ref = static_cast<float>(acc);
                        ASSERT_TRUE(std::isfinite(got));
                        ASSERT_TRUE(std::fabs(got - ref) <= 2.5e-2f * std::max(1.0f, std::fabs(ref)));
                    }
                }
            }
        }
    }
}

// ============================================================================
// Multi-Chunk N-Chip Broadcast (msg-ID Wrap Safety & 4-Rank Bit-Exact Parity)
// ============================================================================
TEST_CASE(c2c_nchip_multichunk_bcast_and_msg_wrap) {
    // 1. 2-Chip multi-chunk (> 9 MiB = > 18 chunks) broadcast must wrap msg strictly in [0x18, kC2cGdmaBarrierBase)
    //    and never collide with kC2cGdmaBarrierBase (0x2A..0x2B) or kC2cCdmaSyncBase (0x2C..0x2F).
    {
        const uint32_t big_bytes = 12u * 1024u * 1024u; // 24 chunks of 512 KiB
        const uint64_t off = 4096ULL;
        for (uint32_t r = 0; r < 2u; ++r) {
            MultiCoreCmdBuffer cmd(4, 0);
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            emit_c2c_broadcast_nchip(cmd, 2u, r, C2cTopologyKind::DualDirect, kTagRopeMask,
                                     off, big_bytes, msg, seq, /*skip_start_barrier=*/true);
            ASSERT_TRUE(msg >= 0x18u && msg < kC2cGdmaBarrierBase);
            cmd.finalize();
            std::vector<TensorBinding> binds = {{0x100000000ULL, make_tagged_addr(kTagRopeMask, 0), 0}};
            VerifyOptions vopts;
            vopts.strict_bindings = true;
            ASSERT_TRUE(verify_cmd_buffer(cmd, binds, vopts).ok);
        }
    }

    // 2. 4-Chip multi-chunk (> 512 KiB, non-uniform tail) broadcast across Switch (Butterfly) & Cascade (3-stage)
    for (C2cTopologyKind topo : {C2cTopologyKind::QuadSwitch, C2cTopologyKind::QuadCascade}) {
        const C2cAllReduceAlgo sim_algo = (topo == C2cTopologyKind::QuadCascade)
                                              ? C2cAllReduceAlgo::Cascade
                                              : C2cAllReduceAlgo::Ring;
        const uint32_t n_bytes = 1024u * 1024u + 16384u; // 2 full 512 KiB chunks + 16 KiB tail
        const uint64_t off = 4096ULL;
        std::array<MultiCoreCmdBuffer, 4> cmds = {
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
            MultiCoreCmdBuffer(4, 0), MultiCoreCmdBuffer(4, 0),
        };
        for (uint32_t r = 0; r < 4u; ++r) {
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            emit_c2c_broadcast_nchip(cmds[r], 4u, r, topo, kTagActNeuron, off, n_bytes, msg, seq,
                                     /*skip_start_barrier=*/true);
            ASSERT_TRUE(msg >= 0x18u && msg < kC2cGdmaBarrierBase);
            // Native 4-rank broadcast uses 2 CDMA steps/chunk on Switch (20 cmds/chunk) and
            // 2 or 3 steps/chunk on Cascade, vs 6 steps/chunk for Ring AllReduce!
            const uint32_t expected_steps =
                (topo == C2cTopologyKind::QuadSwitch) ? 6u : ((r == 1u || r == 2u) ? 9u : 6u);
            ASSERT_EQ(cmds[r].cdma().cmd_count(), expected_steps * 10u);
            cmds[r].finalize();
            std::vector<TensorBinding> binds = {{0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0}};
            VerifyOptions vopts;
            vopts.strict_bindings = true;
            ASSERT_TRUE(verify_cmd_buffer(cmds[r], binds, vopts).ok);
        }
        QuadRankC2cSim sim;
        sim.init(off + n_bytes + 4096u, cmds, sim_algo);
        std::vector<uint8_t> payload(n_bytes);
        for (uint32_t i = 0; i < n_bytes; ++i) payload[i] = static_cast<uint8_t>((i * 53u + 19u) & 0xFFu);
        std::memcpy(sim.chips[0].ddr.data() + off, payload.data(), n_bytes);
        for (size_t r = 1u; r < 4u; ++r) {
            std::memset(sim.chips[r].ddr.data() + off, static_cast<int>(0xC0u + r), n_bytes);
        }
        sim.run();
        for (size_t r = 0u; r < 4u; ++r) {
            ASSERT_EQ(std::memcmp(sim.chips[r].ddr.data() + off, payload.data(), n_bytes), 0);
        }
    }

    // 3. 4-Chip Sharded Router Top-K (router_shard_count=4, Switch Ring & Cascade kRouterShardCascadeFlag)
    //    ISA verification + exact CDMA step count across all 4 ranks.
    for (C2cTopologyKind topo : {C2cTopologyKind::QuadSwitch, C2cTopologyKind::QuadCascade}) {
        const bool is_cascade = (topo == C2cTopologyKind::QuadCascade);
        for (uint32_t r = 0u; r < 4u; ++r) {
            MultiCoreCmdBuffer cmd(4, 0);
            uint16_t msg = 0x18u;
            uint32_t seq = 0u;
            MoeRouterTopKConfig rt;
            rt.M = 1u;
            rt.hidden_size = 2048u;
            rt.n_experts = 256u;
            rt.top_k = 8u;
            rt.gating_func = MoeGatingFunc::Softmax;
            rt.normalize_weights = true;
            rt.compensated_norm = true;
            rt.tag_input = kTagActNeuron;
            rt.offset_input = 0ULL;
            rt.tag_weight = kTagLayerWeights;
            rt.offset_weight = 0ULL;
            rt.tag_scratch = kTagActNeuron;
            rt.offset_router_scores = 65536ULL;
            rt.offset_top_idx_eu = 81920ULL;
            rt.offset_top_w_eu = 98304ULL;
            rt.router_shard_count = 4u;
            rt.router_shard_rank = r | (is_cascade ? kRouterShardCascadeFlag : 0u);
            rt.router_c2c_seq = &seq;
            rt.emit_end_barrier = true;
            emit_moe_router_topk_4core(cmd, rt, msg);
            const uint32_t expected_steps = is_cascade ? ((r == 1u || r == 2u) ? 3u : 2u) : 3u;
            ASSERT_EQ(cmd.cdma().cmd_count(), expected_steps * 10u);
            cmd.finalize();
            std::vector<TensorBinding> binds = {
                {0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0},
                {0x200000000ULL, make_tagged_addr(kTagLayerWeights, 0), 0},
                {0x300000000ULL, make_tagged_addr(13u, 0), 0},
            };
            VerifyOptions vopts;
            vopts.strict_bindings = true;
            ASSERT_TRUE(verify_cmd_buffer(cmd, binds, vopts).ok);
        }
    }
}

TEST_CASE(c2c_prefill_32layer_hybrid_m11_and_m64_dual_rank_parity) {
    // Audit 32-layer 3:1 GDN+FA hybrid prefill across M = 1, 2, 8, 9, 11, 64:
    // 1) Policy resolution: M <= 8 stays single-launch (0), M > 8 defaults to 16L segments.
    ASSERT_EQ(resolve_c2c_prefill_chunk_policy(1u, 32u, 0).max_layers_per_seg, 0u);
    ASSERT_EQ(resolve_c2c_prefill_chunk_policy(2u, 32u, 0).max_layers_per_seg, 0u);
    ASSERT_EQ(resolve_c2c_prefill_chunk_policy(8u, 32u, 0).max_layers_per_seg, 0u);
    ASSERT_EQ(resolve_c2c_prefill_chunk_policy(9u, 32u, 0).max_layers_per_seg, 16u);
    ASSERT_EQ(resolve_c2c_prefill_chunk_policy(11u, 32u, 0).max_layers_per_seg, 16u);
    ASSERT_EQ(resolve_c2c_prefill_chunk_policy(64u, 32u, 0).max_layers_per_seg, 16u);

    // 2) Full 32-layer 3:1 GDN+FA G2 ISA audit at M=11 for default (2x16L) and forced 1x32L.
    {
        constexpr uint32_t kLayers = 32u;
        constexpr uint32_t kM = 11u;
        constexpr uint32_t kH = 256u;
        constexpr uint32_t kFfn = 512u;
        constexpr uint32_t kHeads = 8u;
        constexpr uint32_t kKvHeads = 2u;
        constexpr uint32_t kHeadDim = 32u;
        constexpr uint32_t kGdnK = 4u;
        constexpr uint32_t kGdnV = 8u;
        constexpr uint32_t kGdnHd = 32u;
        constexpr uint32_t kKvBucket = 64u;

        const NeuronLayout nl = plan_neuron_layout(kM, kH, kFfn, kHeads, kKvHeads, kHeadDim,
                                                   /*attn_output_gate=*/true, kGdnK, kGdnV, kGdnHd,
                                                   /*allocate_gate_up=*/false, false);
        const RopeMaskLayout rl = plan_rope_mask_layout(kM, kHeadDim, kKvBucket);

        std::vector<TensorBinding> binds = {
            {0x100000000ULL, make_tagged_addr(kTagActNeuron, 0), 0},
            {0x200000000ULL, make_tagged_addr(kTagLayerWeights, 0), 0},
            {0x300000000ULL, make_tagged_addr(kTagRopeMask, 0), 0},
            {0x310000000ULL, make_tagged_addr(kTagGdnConvState, 0), 0},
            {0x320000000ULL, make_tagged_addr(kTagGdnRecState, 0), 0},
            {0x330000000ULL, make_tagged_addr(16u, 0), 0},
            {0x400000000ULL, make_tagged_addr(kTagKvKRead, 0), 0},
            {0x410000000ULL, make_tagged_addr(kTagKvVRead, 0), 0},
            {0x500000000ULL, make_tagged_addr(kTagKvKWrite, 0), 0},
            {0x510000000ULL, make_tagged_addr(kTagKvVWrite, 0), 0},
        };
        VerifyOptions vopts;
        vopts.strict_bindings = true;

        for (int env_cl : {0, 1, 4, 8, 16, 32}) {
            const auto policy = resolve_c2c_prefill_chunk_policy(kM, kLayers, env_cl);
            MultiCoreCmdBuffer cmd(4, 0);
            uint16_t msg = 0x18;
            uint32_t c2c_seq = 0;
            uint32_t seg_layers = 0;
            size_t n_segs = 0;

            auto flush_and_check = [&]() {
                cmd.finalize();
                VerifyReport rep = verify_cmd_buffer(cmd, binds, vopts);
                ASSERT_TRUE(rep.ok);
                ASSERT_EQ(rep.errors.size(), 0u);
                for (uint32_t c = 0; c < kCoreNum; ++c) {
                    ASSERT_TRUE(cmd.core(c).bdc_cmd_count() < 500000u);
                    ASSERT_TRUE(cmd.core(c).gdma_cmd_count() < 200000u);
                }
                ++n_segs;
                cmd = MultiCoreCmdBuffer(4, 0);
                msg = 0x18;
                c2c_seq = 0;
                seg_layers = 0;
            };

            for (uint32_t i = 0; i < kLayers; ++i) {
                const bool is_gdn = ((i % 4u) != 3u);
                TransformerLayerConfig tcfg;
                tcfg.M = kM;
                tcfg.kv_bucket = kKvBucket;
                tcfg.max_seq = 256u;
                tcfg.hidden_size = kH;
                tcfg.ffn_size = kFfn;
                tcfg.n_heads = kHeads;
                tcfg.n_kv_heads = kKvHeads;
                tcfg.head_dim = kHeadDim;
                tcfg.rotary_dim = kHeadDim;
                tcfg.is_gdn = is_gdn;
                tcfg.gdn_chunkwise_wy = true;
                tcfg.gdn_num_k_heads = kGdnK;
                tcfg.gdn_num_v_heads = kGdnV;
                tcfg.gdn_head_dim = kGdnHd;
                tcfg.gdn_conv_kernel = 4u;
                tcfg.gdn_rec_state_bf16 = true;
                tcfg.gdn_conv_w_tag = 16u;
                tcfg.attn_output_gate = true;
                tcfg.has_qk_norm = true;
                tcfg.gdn_n_seqs = 1u;
                tcfg.gdn_conv_slot_stride = 4096ULL;
                tcfg.gdn_rec_slot_stride = 65536ULL;
                tcfg.quant.is_gdn = is_gdn;
                tcfg.quant.group_size = 32u;
                tcfg.neuron = nl;
                tcfg.rope_mask = rl;
                tcfg.skip_start_barrier = (seg_layers > 0u);
                tcfg.fuse_input_res_norm = (i > 0u);

                TransformerLayerConfig acfg = tcfg;
                acfg.skip_post_attn_res_norm = true;
                emit_transformer_attn_and_resnorm_4core(cmd, acfg, msg);
                emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp,
                                              kM * kH, msg, c2c_seq);

                TransformerLayerConfig fcfg = tcfg;
                fcfg.skip_start_barrier = true;
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                emit_transformer_ffn_4core(cmd, fcfg, msg);
                emit_c2c_allreduce_bf16_2chip(cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp,
                                              kM * kH, msg, c2c_seq);

                ++seg_layers;
                if (i + 1u < kLayers && should_flush_c2c_prefill_segment(cmd, seg_layers, policy)) {
                    flush_and_check();
                }
            }
            if (seg_layers > 0u) flush_and_check();
            if (env_cl == 0 || env_cl == 16) ASSERT_EQ(n_segs, 2u);
            else if (env_cl == 32) ASSERT_EQ(n_segs, 1u);
            else if (env_cl == 1) ASSERT_EQ(n_segs, 32u);
        }
    }

    // 3) G3 Dual-Rank bit-exact parity at M=11 (odd prefill length):
    //    Verifies C2C=0 host reference == chunked C2C=1 == single-launch C2C=1 when KV cache
    //    ION memory is zero-initialized, and confirms uninitialized NaN-poisoned KV slots
    //    corrupt attention outputs if not zeroed on allocation.
    {
        constexpr uint32_t kM = 11u;
        constexpr uint32_t kLayers = 4u;
        constexpr uint32_t kH = 128u;
        constexpr uint32_t kFfn = 256u;
        constexpr uint32_t kHeads = 4u;
        constexpr uint32_t kKvHeads = 1u;
        constexpr uint32_t kHeadDim = 32u;
        constexpr uint32_t kKvBucket = 64u;
        constexpr uint32_t kMaxSeq = 64u;
        constexpr uint32_t kGroupSize = 32u;

        const NeuronLayout nl = plan_neuron_layout(kM, kH, kFfn, kHeads, kKvHeads, kHeadDim,
                                                   false, 0, 0, 0, false, false);
        const RopeMaskLayout rl = plan_rope_mask_layout(kM, kHeadDim, kKvBucket);
        const uint32_t q_dim = kHeads * kHeadDim;
        const uint32_t kv_dim = kKvHeads * kHeadDim;

        struct RankImg {
            std::array<LayerWeightOffsets, kLayers> woff{};
            std::vector<uint8_t> weight_bytes;
            uint64_t kv_stride = 0;
            uint64_t kv_total = 0;
        };
        auto build_img = [&](uint32_t seed) -> RankImg {
            RankImg img;
            uint64_t cur = 0;
            auto alloc_a = [&](size_t bytes) -> uint64_t {
                const uint64_t off = cur;
                cur += align_up_sz(bytes, 256u);
                return off;
            };
            struct PF { uint64_t off; uint32_t len; uint32_t s; };
            struct PQ { uint64_t w; uint64_t q; uint32_t N; uint32_t K; uint32_t s; };
            std::vector<PF> fs;
            std::vector<PQ> qs;
            auto add_n = [&](uint32_t len, uint32_t s) {
                uint64_t o = alloc_a(len * sizeof(float));
                fs.push_back({o, len, s});
                return o;
            };
            auto add_q = [&](uint32_t N, uint32_t K, uint64_t& w, uint64_t& q, uint32_t s) {
                w = alloc_a(static_cast<size_t>(N) * (K / 2u));
                q = alloc_a(static_cast<size_t>(N) * (K / kGroupSize) * sizeof(uint32_t));
                qs.push_back({w, q, N, K, s});
            };
            for (uint32_t l = 0; l < kLayers; ++l) {
                auto& w = img.woff[l];
                w.attn_norm_w = add_n(kH, 11u + l * 7u);
                w.ffn_norm_w  = add_n(kH, 23u + l * 7u);
                w.q_norm_w    = add_n(kHeadDim, 37u + l * 7u);
                w.k_norm_w    = add_n(kHeadDim, 41u + l * 7u);
                const uint32_t rs = seed * 1000u + l * 31u;
                add_q(q_dim, kH, w.q_w, w.q_q, rs + 1u);
                add_q(kv_dim, kH, w.k_w, w.k_q, rs + 2u);
                add_q(kv_dim, kH, w.v_w, w.v_q, rs + 3u);
                add_q(kH, q_dim, w.o_w, w.o_q, rs + 4u);
                add_q(kFfn, kH, w.gate_w, w.gate_q, rs + 5u);
                add_q(kFfn, kH, w.up_w, w.up_q, rs + 6u);
                add_q(kH, kFfn, w.down_w, w.down_q, rs + 7u);
            }
            img.weight_bytes.assign(align_up_sz(static_cast<size_t>(cur), 4096u), 0);
            for (const auto& f : fs) {
                auto* dst = reinterpret_cast<float*>(img.weight_bytes.data() + f.off);
                for (uint32_t i = 0; i < f.len; ++i) {
                    dst[i] = 1.0f + 0.1f * static_cast<float>(static_cast<int>((i * 5u + f.s) % 11u) - 5) / 5.0f;
                }
            }
            for (const auto& q : qs) {
                uint8_t* wp = img.weight_bytes.data() + q.w;
                for (size_t i = 0; i < static_cast<size_t>(q.N) * (q.K / 2u); ++i) {
                    wp[i] = static_cast<uint8_t>(((i * 3u + q.s) & 0xFu) | (((i * 7u + q.s + 1u) & 0xFu) << 4));
                }
                auto* qp = reinterpret_cast<uint32_t*>(img.weight_bytes.data() + q.q);
                for (size_t g = 0; g < static_cast<size_t>(q.N) * (q.K / kGroupSize); ++g) {
                    qp[g] = pack_dq2_scale_zp(f32_to_bf16(0.02f), f32_to_bf16(7.5f));
                }
            }
            img.kv_stride = align_up_sz(static_cast<size_t>(kKvHeads) * kMaxSeq * kHeadDim * sizeof(uint16_t), 4096u);
            img.kv_total = img.kv_stride * kLayers;
            return img;
        };

        const std::array<RankImg, 2> imgs = {build_img(1u), build_img(2u)};
        std::vector<uint16_t> init_hidden(static_cast<size_t>(kM) * kH);
        for (size_t i = 0; i < init_hidden.size(); ++i) {
            init_hidden[i] = f32_to_bf16(static_cast<float>(static_cast<int>((i * 19u + 3u) % 31u) - 15) * 0.05f);
        }
        std::vector<uint8_t> init_rm(static_cast<size_t>(rl.total_bytes), 0);
        {
            auto* cos_p = reinterpret_cast<float*>(init_rm.data() + rl.cos_off);
            auto* sin_p = reinterpret_cast<float*>(init_rm.data() + rl.sin_off);
            auto* mask_p = reinterpret_cast<float*>(init_rm.data() + rl.mask_off);
            for (uint32_t m = 0; m < kM; ++m) {
                for (uint32_t d = 0; d < kHeadDim / 2u; ++d) {
                    const float ang = static_cast<float>(m) * 0.1f / static_cast<float>(1u + d);
                    cos_p[m * (kHeadDim / 2u) + d] = std::cos(ang);
                    sin_p[m * (kHeadDim / 2u) + d] = std::sin(ang);
                }
                for (uint32_t k = 0; k < kKvBucket; ++k) {
                    mask_p[m * kKvBucket + k] = (k <= m) ? 0.0f : -1e9f;
                }
            }
        }

        auto make_cfg = [&](size_t r, uint32_t l) {
            TransformerLayerConfig cfg;
            cfg.M = kM;
            cfg.kv_bucket = kKvBucket;
            cfg.max_seq = kMaxSeq;
            cfg.hidden_size = kH;
            cfg.ffn_size = kFfn;
            cfg.n_heads = kHeads;
            cfg.n_kv_heads = kKvHeads;
            cfg.head_dim = kHeadDim;
            cfg.rotary_dim = kHeadDim;
            cfg.has_qk_norm = true;
            cfg.use_multi_proj = true;
            cfg.use_fused_swiglu = true;
            cfg.use_fused_res_norm = true;
            cfg.use_k_outer_resident_y = true;
            cfg.quant.group_size = kGroupSize;
            cfg.neuron = nl;
            cfg.rope_mask = rl;
            cfg.weights = imgs[r].woff[l];
            cfg.kv_k_layer_offset = l * imgs[r].kv_stride;
            cfg.kv_v_layer_offset = l * imgs[r].kv_stride;
            return cfg;
        };

        auto init_emus = [&](std::array<IsaEmulator, 2>& emus, bool poison_kv_nan) {
            for (size_t r = 0; r < 2u; ++r) {
                emus[r].clear_regions();
                emus[r].alloc_region(kTagActNeuron, static_cast<size_t>(nl.total_bytes), true, true);
                emus[r].write_region(kTagActNeuron, nl.hidden, init_hidden.data(),
                                     init_hidden.size() * sizeof(uint16_t));
                emus[r].alloc_region(kTagLayerWeights, imgs[r].weight_bytes.size(), false, false);
                emus[r].write_region(kTagLayerWeights, 0, imgs[r].weight_bytes.data(),
                                     imgs[r].weight_bytes.size());
                emus[r].alloc_region(kTagRopeMask, init_rm.size(), false, false);
                emus[r].write_region(kTagRopeMask, 0, init_rm.data(), init_rm.size());
                auto* kr = emus[r].alloc_region(kTagKvKRead, static_cast<size_t>(imgs[r].kv_total), true, false);
                auto* vr = emus[r].alloc_region(kTagKvVRead, static_cast<size_t>(imgs[r].kv_total), true, false);
                if (poison_kv_nan) {
                    // Simulate uninitialized ION DDR carrying stale BF16 qNaN (0x7FC0) in padded KV slots
                    std::vector<uint16_t> nans(static_cast<size_t>(imgs[r].kv_total) / 2u, 0x7FC0u);
                    std::memcpy(kr, nans.data(), static_cast<size_t>(imgs[r].kv_total));
                    std::memcpy(vr, nans.data(), static_cast<size_t>(imgs[r].kv_total));
                }
                emus[r].bind_alias_region(kTagKvKWrite, kTagKvKRead, 0,
                                          static_cast<size_t>(imgs[r].kv_total), true);
                emus[r].bind_alias_region(kTagKvVWrite, kTagKvVRead, 0,
                                          static_cast<size_t>(imgs[r].kv_total), true);
            }
        };

        auto read_out = [&](const IsaEmulator& emu) {
            const size_t n = static_cast<size_t>(kM) * kH;
            std::vector<uint16_t> h(n), p(n);
            emu.read_region(kTagActNeuron, nl.hidden, h.data(), n * sizeof(uint16_t));
            emu.read_region(kTagActNeuron, nl.proj_tmp, p.data(), n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) {
                h[i] = f32_to_bf16(bf16_to_f32(h[i]) + bf16_to_f32(p[i]));
            }
            return h;
        };

        // Reference: C2C=0 host BF16 AllReduce with zero-initialized KV cache
        std::array<IsaEmulator, 2> ref_emus;
        init_emus(ref_emus, /*poison_kv_nan=*/false);
        for (uint32_t l = 0; l < kLayers; ++l) {
            for (size_t r = 0; r < 2u; ++r) {
                TransformerLayerConfig acfg = make_cfg(r, l);
                acfg.fuse_input_res_norm = (l > 0u);
                acfg.skip_post_attn_res_norm = true;
                MultiCoreCmdBuffer acmd(4, 0);
                uint16_t msg = 0x18;
                emit_transformer_attn_and_resnorm_4core(acmd, acfg, msg);
                acmd.finalize();
                ASSERT_TRUE(ref_emus[r].execute(acmd).ok);
            }
            const size_t n = static_cast<size_t>(kM) * kH;
            std::vector<uint16_t> p0(n), p1(n);
            ref_emus[0].read_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
            ref_emus[1].read_region(kTagActNeuron, nl.proj_tmp, p1.data(), n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) p0[i] = f32_to_bf16(bf16_to_f32(p0[i]) + bf16_to_f32(p1[i]));
            ref_emus[0].write_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
            ref_emus[1].write_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));

            for (size_t r = 0; r < 2u; ++r) {
                TransformerLayerConfig fcfg = make_cfg(r, l);
                fcfg.ffn_starts_with_res_norm = true;
                fcfg.skip_end_residual = true;
                MultiCoreCmdBuffer fcmd(4, 0);
                uint16_t msg = 0x18;
                emit_transformer_ffn_4core(fcmd, fcfg, msg);
                fcmd.finalize();
                ASSERT_TRUE(ref_emus[r].execute(fcmd).ok);
            }
            ref_emus[0].read_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
            ref_emus[1].read_region(kTagActNeuron, nl.proj_tmp, p1.data(), n * sizeof(uint16_t));
            for (size_t i = 0; i < n; ++i) p0[i] = f32_to_bf16(bf16_to_f32(p0[i]) + bf16_to_f32(p1[i]));
            ref_emus[0].write_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
            ref_emus[1].write_region(kTagActNeuron, nl.proj_tmp, p0.data(), n * sizeof(uint16_t));
        }
        const auto ref_out = read_out(ref_emus[0]);
        for (uint16_t v : ref_out) {
            ASSERT_TRUE(std::isfinite(bf16_to_f32(v)));
        }

        // Compare chunked (1L, 2L) and single-launch (4L) C2C=1 against C2C=0 host reference
        for (int cl : {1, 2, 4}) {
            const auto pol = resolve_c2c_prefill_chunk_policy(kM, kLayers, cl);
            std::array<std::vector<std::unique_ptr<MultiCoreCmdBuffer>>, 2> segs;
            for (size_t r = 0; r < 2u; ++r) {
                auto cmd = std::make_unique<MultiCoreCmdBuffer>(4, 0);
                uint16_t msg = 0x18;
                uint32_t c2c_seq = 0;
                uint32_t seg_layers = 0;
                for (uint32_t l = 0; l < kLayers; ++l) {
                    TransformerLayerConfig acfg = make_cfg(r, l);
                    acfg.skip_start_barrier = (seg_layers > 0u);
                    acfg.fuse_input_res_norm = (l > 0u);
                    acfg.skip_post_attn_res_norm = true;
                    emit_transformer_attn_and_resnorm_4core(*cmd, acfg, msg);
                    emit_c2c_allreduce_bf16_2chip(*cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp,
                                                  kM * kH, msg, c2c_seq);
                    TransformerLayerConfig fcfg = make_cfg(r, l);
                    fcfg.skip_start_barrier = true;
                    fcfg.ffn_starts_with_res_norm = true;
                    fcfg.skip_end_residual = true;
                    emit_transformer_ffn_4core(*cmd, fcfg, msg);
                    emit_c2c_allreduce_bf16_2chip(*cmd, kTagActNeuron, nl.proj_tmp, nl.proj_tmp,
                                                  kM * kH, msg, c2c_seq);
                    ++seg_layers;
                    if (l + 1u < kLayers && should_flush_c2c_prefill_segment(*cmd, seg_layers, pol)) {
                        cmd->finalize();
                        segs[r].push_back(std::move(cmd));
                        cmd = std::make_unique<MultiCoreCmdBuffer>(4, 0);
                        msg = 0x18;
                        c2c_seq = 0;
                        seg_layers = 0;
                    }
                }
                if (seg_layers > 0u) {
                    cmd->finalize();
                    segs[r].push_back(std::move(cmd));
                }
            }
            ASSERT_EQ(segs[0].size(), segs[1].size());

            std::array<IsaEmulator, 2> emus;
            init_emus(emus, /*poison_kv_nan=*/false);
            for (size_t s = 0; s < segs[0].size(); ++s) {
                ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(
                                emus[0], emus[1], *segs[0][s], *segs[1][s], true).ok);
            }
            const auto out0 = read_out(emus[0]);
            const auto out1 = read_out(emus[1]);
            ASSERT_EQ(out0.size(), ref_out.size());
            ASSERT_EQ(std::memcmp(out0.data(), ref_out.data(), ref_out.size() * sizeof(uint16_t)), 0);
            ASSERT_EQ(std::memcmp(out1.data(), ref_out.data(), ref_out.size() * sizeof(uint16_t)), 0);

            // Prove stale unzeroed NaN KV slots propagate NaN (why MultiBufferState must zero ION)
            if (cl == 4) {
                std::array<IsaEmulator, 2> dirty_emus;
                init_emus(dirty_emus, /*poison_kv_nan=*/true);
                ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(
                                dirty_emus[0], dirty_emus[1], *segs[0][0], *segs[1][0], true).ok);
                const auto dirty_out = read_out(dirty_emus[0]);
                bool saw_nan = false;
                for (uint16_t v : dirty_out) {
                    if (!std::isfinite(bf16_to_f32(v))) {
                        saw_nan = true;
                        break;
                    }
                }
                ASSERT_TRUE(saw_nan);
            }
        }
    }
}

TEST_CASE(c2c_single_core_copy_up_to_8192_elems) {
    // Payloads up to 8192 BF16 elements (16 KiB, covering H=5120..8192) use
    // Core 3 single-core DDR<->L2 staging with zero 4-core GDMA-only barriers.
    for (uint32_t n_elems : {5120u, 8192u}) {
        MultiCoreCmdBuffer cmd2(4, 0);
        uint16_t msg = 0x18;
        uint32_t seq = 0;
        emit_c2c_allreduce_bf16_2chip(cmd2, kTagActNeuron, 0ULL, 0ULL, n_elems, msg, seq,
                                      /*skip_start_barrier=*/true);
        cmd2.finalize();
        ASSERT_TRUE(verify_cmd_buffer(cmd2).ok);
        // Core 0/1/2 only emit the ending all-cores barrier (2 GDMA sys cmds + chain_end = 3).
        for (uint32_t c = 0; c < 3u; ++c) {
            ASSERT_EQ(cmd2.core(c).gdma_cmd_count(), 3u);
        }

        // Dual-rank ISA emulation bit-exact check against BF16 addition reference
        std::array<IsaEmulator, 2> emus;
        std::vector<uint16_t> r0(n_elems), r1(n_elems), ref(n_elems);
        for (uint32_t i = 0; i < n_elems; ++i) {
            const float a = static_cast<float>((int(i % 29) - 14)) * 0.125f;
            const float b = static_cast<float>((int((i * 7) % 31) - 15)) * 0.125f;
            r0[i] = f32_to_bf16(a);
            r1[i] = f32_to_bf16(b);
            ref[i] = f32_to_bf16(bf16_to_f32(r0[i]) + bf16_to_f32(r1[i]));
        }
        const size_t bytes = static_cast<size_t>(n_elems) * sizeof(uint16_t);
        std::memcpy(emus[0].alloc_region(kTagActNeuron, bytes), r0.data(), bytes);
        std::memcpy(emus[1].alloc_region(kTagActNeuron, bytes), r1.data(), bytes);
        ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(emus[0], emus[1], cmd2, cmd2, true).ok);
        ASSERT_EQ(std::memcmp(emus[0].region_data(kTagActNeuron), ref.data(), bytes), 0);
        ASSERT_EQ(std::memcmp(emus[1].region_data(kTagActNeuron), ref.data(), bytes), 0);

        // 4-chip AllReduce also accepts up to 8192 elements on its single-core path
        for (uint32_t rank = 0; rank < 4u; ++rank) {
            MultiCoreCmdBuffer cmd4(4, 0);
            uint16_t m4 = 0x18;
            uint32_t s4 = 0;
            emit_c2c_allreduce_bf16_nchip(cmd4, 4u, rank, C2cTopologyKind::QuadSwitch,
                                          kTagActNeuron, 0ULL, 0ULL, n_elems, m4, s4, true);
            cmd4.finalize();
            ASSERT_TRUE(verify_cmd_buffer(cmd4).ok);
            for (uint32_t c = 0; c < 3u; ++c) {
                ASSERT_EQ(cmd4.core(c).gdma_cmd_count(), 3u);
            }
        }
    }
}

TEST_CASE(c2c_appendable_layer_template_bit_exact) {
    // Verify AppendableCoreTemplate + LayerBindings::apply + CdmaCmdStream::append_raw
    // produces exact instruction counts and bit-exact dual-rank outputs vs direct emission
    // across a multi-layer C2C decode sequence with input broadcast prologue.
    constexpr uint32_t kM = 4u;
    constexpr uint32_t kLayers = 4u;
    constexpr uint32_t kH = 128u;
    constexpr uint32_t kFfn = 256u;
    constexpr uint32_t kHeads = 4u;
    constexpr uint32_t kKvHeads = 1u;
    constexpr uint32_t kHeadDim = 32u;
    constexpr uint32_t kKvBucket = 64u;
    constexpr uint32_t kMaxSeq = 64u;
    constexpr uint32_t kGroupSize = 32u;

    const NeuronLayout nl = plan_neuron_layout(kM, kH, kFfn, kHeads, kKvHeads, kHeadDim,
                                               false, 0, 0, 0, false, false);
    const RopeMaskLayout rl = plan_rope_mask_layout(kM, kHeadDim, kKvBucket);
    const uint32_t q_dim = kHeads * kHeadDim;
    const uint32_t kv_dim = kKvHeads * kHeadDim;

    struct LayerImg {
        std::array<LayerWeightOffsets, kLayers> woff{};
        std::vector<uint8_t> weight_bytes;
        uint64_t kv_stride_bytes = 0;
        uint64_t kv_total_bytes = 0;
    };
    auto make_img = [&](uint32_t seed_base) -> LayerImg {
        LayerImg img;
        uint64_t cur = 0;
        auto alloc = [&](size_t b) { uint64_t o = cur; cur += align_up_sz(b, 256u); return o; };
        struct F32Fill { uint64_t off; uint32_t len; uint32_t seed; };
        struct Q4Fill { uint64_t w, q; uint32_t N, K, seed; };
        std::vector<F32Fill> f32s;
        std::vector<Q4Fill> q4s;
        auto add_q4 = [&](uint32_t N, uint32_t K, uint64_t& w, uint64_t& q, uint32_t s) {
            w = alloc(size_t(N) * (K / 2u));
            q = alloc(size_t(N) * (K / kGroupSize) * 4u);
            q4s.push_back({w, q, N, K, s});
        };
        for (uint32_t l = 0; l < kLayers; ++l) {
            auto& w = img.woff[l];
            w.attn_norm_w = alloc(kH * 4u); f32s.push_back({w.attn_norm_w, kH, 10u + l});
            w.ffn_norm_w = alloc(kH * 4u);  f32s.push_back({w.ffn_norm_w, kH, 20u + l});
            add_q4(q_dim, kH, w.q_w, w.q_q, seed_base + l * 31u + 1u);
            add_q4(kv_dim, kH, w.k_w, w.k_q, seed_base + l * 31u + 2u);
            add_q4(kv_dim, kH, w.v_w, w.v_q, seed_base + l * 31u + 3u);
            add_q4(kH, q_dim, w.o_w, w.o_q, seed_base + l * 31u + 4u);
            add_q4(kFfn, kH, w.gate_w, w.gate_q, seed_base + l * 31u + 5u);
            add_q4(kFfn, kH, w.up_w, w.up_q, seed_base + l * 31u + 6u);
            add_q4(kH, kFfn, w.down_w, w.down_q, seed_base + l * 31u + 7u);
        }
        img.weight_bytes.assign(cur, 0);
        for (const auto& f : f32s) {
            auto* p = reinterpret_cast<float*>(img.weight_bytes.data() + f.off);
            for (uint32_t i = 0; i < f.len; ++i)
                p[i] = 1.0f + 0.1f * std::sin(float((f.seed + i) * 13u));
        }
        for (const auto& q : q4s) {
            uint8_t* wp = img.weight_bytes.data() + q.w;
            auto* qp = reinterpret_cast<uint32_t*>(img.weight_bytes.data() + q.q);
            for (uint32_t n = 0; n < q.N; ++n) {
                for (uint32_t k = 0; k < q.K; k += 2u) {
                    uint8_t q0 = uint8_t(6u + ((q.seed + n * 5u + k) % 5u));
                    uint8_t q1 = uint8_t(6u + ((q.seed + n * 5u + k + 1u) % 5u));
                    wp[size_t(n) * (q.K / 2u) + k / 2u] = uint8_t((q1 << 4) | (q0 & 0xFu));
                }
                for (uint32_t g = 0; g < q.K / kGroupSize; ++g) {
                    qp[size_t(n) * (q.K / kGroupSize) + g] =
                        pack_dq2_scale_zp(f32_to_bf16(0.04f), f32_to_bf16(-0.32f));
                }
            }
        }
        img.kv_stride_bytes = align_up_sz(uint64_t(kKvHeads) * kMaxSeq * kHeadDim * 2ULL, 4096u);
        img.kv_total_bytes = img.kv_stride_bytes * kLayers;
        return img;
    };
    const std::array<LayerImg, 2> imgs = {make_img(1000u), make_img(5000u)};

    auto make_cfg = [&](size_t r, uint32_t l) {
        TransformerLayerConfig tc;
        tc.M = kM;
        tc.kv_bucket = kKvBucket;
        tc.max_seq = kMaxSeq;
        tc.hidden_size = kH;
        tc.ffn_size = kFfn;
        tc.n_heads = kHeads;
        tc.n_kv_heads = kKvHeads;
        tc.head_dim = kHeadDim;
        tc.rotary_dim = kHeadDim;
        tc.rms_eps = 1e-6f;
        tc.use_fused_swiglu = true;
        tc.use_fused_res_norm = true;
        tc.neuron = nl;
        tc.rope_mask = rl;
        tc.quant.group_size = kGroupSize;
        tc.quant.q_bits = tc.quant.k_bits = tc.quant.v_bits = tc.quant.o_bits = 4u;
        tc.quant.gate_bits = tc.quant.up_bits = tc.quant.down_bits = 4u;
        tc.weights = imgs[r].woff[l];
        tc.kv_k_layer_offset = uint64_t(l) * imgs[r].kv_stride_bytes;
        tc.kv_v_layer_offset = uint64_t(l) * imgs[r].kv_stride_bytes;
        tc.skip_start_barrier = true;
        tc.fuse_input_res_norm = (l > 0u);
        return tc;
    };

    auto emit_layer = [&](MultiCoreCmdBuffer& dst, const TransformerLayerConfig& tcfg,
                          uint16_t& msg, uint32_t& seq) {
        TransformerLayerConfig acfg = tcfg;
        acfg.skip_post_attn_res_norm = true;
        emit_transformer_attn_and_resnorm_4core(dst, acfg, msg);
        emit_c2c_allreduce_bf16_2chip(dst, kTagActNeuron, nl.proj_tmp, nl.proj_tmp,
                                      kM * kH, msg, seq);
        TransformerLayerConfig fcfg = tcfg;
        fcfg.skip_start_barrier = true;
        fcfg.ffn_starts_with_res_norm = true;
        fcfg.skip_end_residual = true;
        emit_transformer_ffn_4core(dst, fcfg, msg);
        emit_c2c_allreduce_bf16_2chip(dst, kTagActNeuron, nl.proj_tmp, nl.proj_tmp,
                                      kM * kH, msg, seq);
    };

    auto build_direct = [&](size_t r) {
        MultiCoreCmdBuffer cmd(4, 0);
        uint16_t msg = 0x18;
        uint32_t seq = 0;
        emit_c2c_broadcast_2chip(cmd, uint32_t(r), kTagActNeuron, nl.hidden, kM * kH * 2u, msg, seq, true);
        emit_c2c_broadcast_2chip(cmd, uint32_t(r), kTagRopeMask, 0ULL, uint32_t(rl.total_bytes), msg, seq, true);
        for (uint32_t l = 0; l < kLayers; ++l) emit_layer(cmd, make_cfg(r, l), msg, seq);
        cmd.finalize();
        return cmd;
    };

    auto build_templated = [&](size_t r) {
        MultiCoreCmdBuffer cmd(4, 0);
        uint16_t msg = 0x18;
        uint32_t seq = 0;
        emit_c2c_broadcast_2chip(cmd, uint32_t(r), kTagActNeuron, nl.hidden, kM * kH * 2u, msg, seq, true);
        emit_c2c_broadcast_2chip(cmd, uint32_t(r), kTagRopeMask, 0ULL, uint32_t(rl.total_bytes), msg, seq, true);
        struct Tpl {
            bool fuse_in = false;
            uint16_t start_msg = 0x18;
            uint16_t end_msg = 0x18;
            uint32_t seq_parity = 0;
            uint32_t seq_delta = 0;
            MultiCoreCmdBuffer raw;
            std::array<AppendableCoreTemplate, kCoreNum> cores;
        };
        std::vector<Tpl> tpls;
        for (uint32_t l = 0; l < kLayers; ++l) {
            TransformerLayerConfig unbound = make_cfg(r, l);
            const auto binding = backend::unbind_tp_prefill_layer(unbound);
            const uint16_t prev_last = static_cast<uint16_t>(
                0x18u + ((msg >= 0x18u ? (msg - 0x18u) : 0u) + 17u) % 18u);
            const uint16_t start_msg = (prev_last == 0x18u) ? uint16_t{0x19u} : uint16_t{0x18u};
            const uint32_t seq_parity = seq & 1u;
            Tpl* hit = nullptr;
            for (auto& t : tpls) {
                if (t.fuse_in == unbound.fuse_input_res_norm &&
                    t.start_msg == start_msg && t.seq_parity == seq_parity) {
                    hit = &t;
                    break;
                }
            }
            if (!hit) {
                Tpl t;
                t.fuse_in = unbound.fuse_input_res_norm;
                t.start_msg = start_msg;
                t.seq_parity = seq_parity;
                t.raw = MultiCoreCmdBuffer(4, 0);
                for (uint32_t c = 0; c < kCoreNum; ++c) t.raw.core(c).set_record_cmd_offsets(true);
                uint16_t tm = start_msg;
                uint32_t ts = seq_parity;
                emit_layer(t.raw, unbound, tm, ts);
                t.end_msg = tm;
                t.seq_delta = ts - seq_parity;
                for (uint32_t c = 0; c < kCoreNum; ++c) t.cores[c] = t.raw.core(c).extract_appendable_template();
                tpls.push_back(std::move(t));
                hit = &tpls.back();
            }
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                uint8_t* gp = cmd.core(c).append_appendable_template(hit->cores[c]);
                if (gp) binding.apply(hit->raw.core(c), gp);
            }
            cmd.cdma().append_raw(hit->raw.cdma());
            msg = hit->end_msg;
            seq += hit->seq_delta;
        }
        // Only 2 templates compiled across 4 layers (layer 0 vs layers 1..3)!
        ASSERT_EQ(tpls.size(), 2u);
        cmd.finalize();
        return cmd;
    };

    const std::array<MultiCoreCmdBuffer, 2> direct = {build_direct(0), build_direct(1)};
    const std::array<MultiCoreCmdBuffer, 2> templated = {build_templated(0), build_templated(1)};
    for (size_t r = 0; r < 2u; ++r) {
        ASSERT_TRUE(verify_cmd_buffer(direct[r]).ok);
        ASSERT_TRUE(verify_cmd_buffer(templated[r]).ok);
        ASSERT_EQ(templated[r].cdma().cmd_count(), direct[r].cdma().cmd_count());
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            ASSERT_EQ(templated[r].core(c).bdc_cmd_count(), direct[r].core(c).bdc_cmd_count());
            ASSERT_EQ(templated[r].core(c).gdma_cmd_count(), direct[r].core(c).gdma_cmd_count());
        }
    }

    auto init_emus = [&](std::array<IsaEmulator, 2>& emus) {
        for (size_t r = 0; r < 2u; ++r) {
            auto* neu = emus[r].alloc_region(kTagActNeuron, nl.total_bytes);
            std::memset(neu, (r == 0u) ? 0 : 0xDE, nl.total_bytes);
            if (r == 0u) {
                auto* hp = reinterpret_cast<uint16_t*>(neu + nl.hidden);
                for (uint32_t i = 0; i < kM * kH; ++i)
                    hp[i] = f32_to_bf16(0.5f * std::sin(float(i) * 0.13f));
            }
            auto* rm = emus[r].alloc_region(kTagRopeMask, rl.total_bytes);
            std::memset(rm, (r == 0u) ? 0 : 0xAD, rl.total_bytes);
            if (r == 0u) {
                auto* cos_p = reinterpret_cast<float*>(rm + rl.cos_off);
                auto* sin_p = reinterpret_cast<float*>(rm + rl.sin_off);
                auto* mask_p = reinterpret_cast<float*>(rm + rl.mask_off);
                for (uint32_t m = 0; m < kM; ++m) {
                    for (uint32_t d = 0; d < kHeadDim / 2u; ++d) {
                        cos_p[m * (kHeadDim / 2u) + d] = std::cos(float(m + 1u) * 0.05f * float(d + 1u));
                        sin_p[m * (kHeadDim / 2u) + d] = std::sin(float(m + 1u) * 0.05f * float(d + 1u));
                    }
                    for (uint32_t k = 0; k < kKvBucket; ++k)
                        mask_p[m * kKvBucket + k] = (k <= m) ? 0.0f : -1e9f;
                }
            }
            std::memcpy(emus[r].alloc_region(kTagLayerWeights, imgs[r].weight_bytes.size()),
                        imgs[r].weight_bytes.data(), imgs[r].weight_bytes.size());
            auto* kk = emus[r].alloc_region(kTagKvKRead, imgs[r].kv_total_bytes);
            auto* kv = emus[r].alloc_region(kTagKvVRead, imgs[r].kv_total_bytes);
            std::memset(kk, 0, imgs[r].kv_total_bytes);
            std::memset(kv, 0, imgs[r].kv_total_bytes);
            emus[r].bind_alias_region(kTagKvKWrite, kTagKvKRead, 0, imgs[r].kv_total_bytes, true);
            emus[r].bind_alias_region(kTagKvVWrite, kTagKvVRead, 0, imgs[r].kv_total_bytes, true);
        }
    };

    std::array<IsaEmulator, 2> emu_direct, emu_tpl;
    init_emus(emu_direct);
    init_emus(emu_tpl);
    ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(emu_direct[0], emu_direct[1], direct[0], direct[1], true).ok);
    ASSERT_TRUE(IsaEmulator::execute_dual_rank_c2c(emu_tpl[0], emu_tpl[1], templated[0], templated[1], true).ok);

    const size_t out_bytes = size_t(kM) * kH * sizeof(uint16_t);
    for (size_t r = 0; r < 2u; ++r) {
        ASSERT_EQ(std::memcmp(emu_tpl[r].region_data(kTagActNeuron) + nl.proj_tmp,
                              emu_direct[r].region_data(kTagActNeuron) + nl.proj_tmp,
                              out_bytes),
                  0);
        ASSERT_EQ(std::memcmp(emu_tpl[r].region_data(kTagActNeuron) + nl.hidden,
                              emu_direct[r].region_data(kTagActNeuron) + nl.hidden,
                              out_bytes),
                  0);
    }
}

int main() {
    return test_fw::run_all("c2c allreduce");
}
