#include "cv84x6/isa.hpp"
#include "cv84x6/jit_layer.hpp"
#include "cv84x6/runtime.hpp"
#include "isa_verifier.hpp"
#include "static_program.hpp"
#include "test_framework.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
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

int main() {
    return test_fw::run_all("c2c allreduce");
}
