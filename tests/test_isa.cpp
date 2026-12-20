#include "cv84x6/isa.hpp"
#include "cv84x6/runtime.hpp"
#include "test_framework.hpp"

#include <array>
#include <cstdint>
#include <cstring>

using namespace cv84x6;

namespace {

template <size_t N>
void assert_words_eq(const std::array<uint8_t, N>& got,
                     const std::array<uint32_t, N / 4>& expected_le) {
    for (size_t i = 0; i < N / 4; ++i) {
        uint32_t w = 0;
        std::memcpy(&w, got.data() + i * 4, 4);
        ASSERT_EQ(w, expected_le[i]);
    }
}

} // namespace

// Verify exact bit-for-bit encoding against silicon-verified EVB descriptors (w4_g32_m1)
TEST_CASE(test_sys_send_wait_end_silicon_exact) {
    // From EVB w4_g32_m1 bdc_c0.bin:
    //   0000: 00000000 00011e00 00080018 00000000  (SYS send_msg msg=0x18 cnt=8 dep=0)
    //   0010: 00020000 00013e00 00080018 00000000  (SYS wait_msg msg=0x18 cnt=8 dep=1)
    //   0140: 00000000 0003fe00 00000002 00000000  (SYS end imm=2 dep=0)
    assert_words_eq(TiuSysDesc::send_msg(0x18, 8, 0).encode(),
                    {0x00000000u, 0x00011e00u, 0x00080018u, 0x00000000u});
    assert_words_eq(TiuSysDesc::wait_msg(0x18, 8, 1).encode(),
                    {0x00020000u, 0x00013e00u, 0x00080018u, 0x00000000u});
    assert_words_eq(TiuSysDesc::end(0).encode(),
                    {0x00000000u, 0x0003fe00u, 0x00000002u, 0x00000000u});
}

TEST_CASE(test_sdma_sys_silicon_exact) {
    auto s = DmaSysDesc::send_msg(0x18, 8, 1).encode();
    ASSERT_EQ(read_bits(s.data(), s.size(), 3, 1), 1u);     // cmd_short
    ASSERT_EQ(read_bits(s.data(), s.size(), 32, 5), 6u);    // cmd_type
    ASSERT_EQ(read_bits(s.data(), s.size(), 37, 3), 3u);    // sp_func=SendMsg
    ASSERT_EQ(read_bits(s.data(), s.size(), 64, 21), 1u);   // cmd_id_dep
    ASSERT_EQ(read_bits(s.data(), s.size(), 96, 32), 0x80018u);

    auto w = DmaSysDesc::wait_msg(0x18, 8, 2).encode();
    ASSERT_EQ(read_bits(w.data(), w.size(), 37, 3), 4u);    // sp_func=WaitMsg
    ASSERT_EQ(read_bits(w.data(), w.size(), 64, 21), 2u);
    ASSERT_EQ(read_bits(w.data(), w.size(), 96, 32), 0x80018u);

    auto e = DmaSysDesc::chain_end(0).encode();
    ASSERT_EQ(read_bits(e.data(), e.size(), 37, 3), 0u);    // sp_func=ChainEnd
    ASSERT_EQ(read_bits(e.data(), e.size(), 96, 32), 2u);
}

TEST_CASE(test_srq_sdq_dq2_silicon_exact) {
    // From EVB w4_g32_m1 bdc_c0.bin @0x40:
    //   0040: 00100001 0018a820 030a0006 00050000
    //   0050: 00a00001 10000001 00034280 00000000
    //   0060: 00000000 00000000 00000000 00000000
    RqDqDesc d;
    d.cmd_short = 1;
    d.cmd_id_dep = make_op_dep(8); // 0x100008
    d.tsk_typ = 4;
    d.tsk_eu_typ = RqDqEuType::Dq2;
    d.opt_opd0_sign = 0;
    d.opt_res0_sign = 1;
    d.opt_res0_prec = TiuPrec::Bf16;
    d.opt_opd0_prec = TiuPrec::Int4;
    d.opd2_n_str = RqDqDesc::encode_dq2_gsize(32);
    d.res0_addr = 0xc280;
    d.opd0_addr = 0x5000;
    d.res0_n = 1;
    d.res0_c = 160;
    d.res0_h = 1;
    d.res0_w = 4096;
    d.opd1_addr = 0x34280;

    assert_words_eq(d.encode(), {
        0x00100001u, 0x0018a820u, 0x030a0006u, 0x00050000u,
        0x00a00001u, 0x10000001u, 0x00034280u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
    });

    // Also verify W4-g128 from bare_bins bdc_c0.bin @0x40:
    //   0040: 00100001 0018a820 001c0016 00002000
    //   0050: 00200001 01000001 00001700 00000000
    RqDqDesc d128;
    d128.cmd_short = 1;
    d128.cmd_id_dep = make_op_dep(8);
    d128.tsk_typ = 4;
    d128.tsk_eu_typ = RqDqEuType::Dq2;
    d128.opt_res0_sign = 1;
    d128.opt_res0_prec = TiuPrec::Bf16;
    d128.opt_opd0_prec = TiuPrec::Int4;
    d128.opd2_n_str = RqDqDesc::encode_dq2_gsize(128);
    d128.res0_addr = 0x700;
    d128.opd0_addr = 0x200;
    d128.res0_n = 1;
    d128.res0_c = 32;
    d128.res0_h = 1;
    d128.res0_w = 256;
    d128.opd1_addr = 0x1700;

    assert_words_eq(d128.encode(), {
        0x00100001u, 0x0018a820u, 0x001c0016u, 0x00002000u,
        0x00200001u, 0x01000001u, 0x00001700u, 0x00000000u,
        0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
    });
}

TEST_CASE(test_smm2_and_scw_sbc_silicon_exact) {
    // From EVB w4_g32_m1 bdc_c0.bin @0x70 (sMM2):
    //   0070: 00100289 809ca420 000100a0 10000001
    //   0080: 0080a001 0000c280 0000a000 00000000
    Mm2Desc m;
    m.cmd_short = 1;
    m.opt_opd5_const = 1;
    m.opt_opd2_prec = TiuPrec::Fp32;
    m.opt_opd1_prec = TiuPrec::Bf16;
    m.cmd_id_dep = make_op_dep(8);
    m.tsk_typ = 2;
    m.tsk_eu_typ = Mm2EuType::NT;
    m.opt_opd0_sign = 1;
    m.opt_opd1_sign = 1;
    m.opt_res0_prec = TiuPrec::Bf16;
    m.opt_res0_sign = 1;
    m.opt_opd2_const = 1;
    m.res0_c = 160;
    m.res0_w = 1;
    m.opd1_c = 1;
    m.opd1_w = 4096;
    m.opt_opd0_prec = TiuPrec::Bf16;
    m.res0_addr = 0x20280;
    m.opd0_addr = 0xc280;
    m.opd1_addr = 0xa000;

    assert_words_eq(m.encode(), {
        0x00100289u, 0x809ca420u, 0x000100a0u, 0x10000001u,
        0x0080a001u, 0x0000c280u, 0x0000a000u, 0x00000000u
    });

    // From EVB w4_g32_m1 bdc_c0.bin @0x90 (sCW_sBC wc_ts):
    //   0090: 00100001 00042a20 00010001 00a00001
    //   00a0: 000100a0 00000000 0000c140 00020280
    CwBcDesc c;
    c.cmd_short = 1;
    c.cmd_id_dep = make_op_dep(8);
    c.tsk_typ = 5;
    c.tsk_eu_typ = CwBcEuType::WcTs;
    c.opt_res0_prec = TiuPrec::Bf16;
    c.res0_n = 1;
    c.res0_c = 1;
    c.res0_h = 1;
    c.res0_w = 160;
    c.opd0_c = 160;
    c.opd0_w = 1;
    c.res0_addr = 0xc140;
    c.opd0_addr = 0x20280;

    assert_words_eq(c.encode(), {
        0x00100001u, 0x00042a20u, 0x00010001u, 0x00a00001u,
        0x000100a0u, 0x00000000u, 0x0000c140u, 0x00020280u
    });
}

TEST_CASE(test_dma_tensor_and_matrix_bitfields) {
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Bf16;
    d.cmd_id_dep = make_op_dep(42);
    d.src_nstride = 65536;
    d.src_cstride = 4096;
    d.src_hstride = 4096;
    d.src_wstride = 1;
    d.dst_nstride = 16384;
    d.dst_cstride = 4096;
    d.dst_hstride = 4096;
    d.dst_wstride = 1;
    d.src_nsize = 1;
    d.src_csize = 64;
    d.src_hsize = 1;
    d.src_wsize = 4096;
    d.dst_nsize = 1;
    d.dst_csize = 64;
    d.dst_hsize = 1;
    d.dst_wsize = 4096;
    d.src_addr = make_tagged_addr(7, 0x123456789ULL);
    d.dst_addr = make_lmem_dma_addr(0x1f000);
    d.reduce_enable = 1;
    d.reduce_opcode = 3;
    d.reduce_op_sum = 1;
    d.scale_const_val = 0x3f80;

    auto bytes = d.encode();
    ASSERT_EQ(read_bits(bytes.data(), 96, 1, 1), 1u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 32, 5), 0u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 41, 4), 5u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 64, 21), make_op_dep(42));
    ASSERT_EQ(read_bits(bytes.data(), 96, 128, 32), 65536u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 384, 16), 1u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 400, 16), 64u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 432, 16), 4096u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 512, 45), make_tagged_addr(7, 0x123456789ULL));
    ASSERT_EQ(read_bits(bytes.data(), 96, 576, 45), make_lmem_dma_addr(0x1f000));
    ASSERT_EQ(read_bits(bytes.data(), 96, 640, 1), 1u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 641, 3), 3u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 644, 1), 1u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 656, 16), 0x3f80u);
    ASSERT_EQ(read_bits(bytes.data(), 96, 704, 32), 0xFFFFFFFFu);
    ASSERT_EQ(read_bits(bytes.data(), 96, 736, 32), 0xFFFFFFFFu);

    DmaMatrixDesc dm;
    dm.sp_func = 1;
    dm.src_data_format = DmaFormat::Bf16;
    dm.cmd_id_dep = make_op_dep(5);
    dm.src_addr = make_tagged_addr(4, 0x8000);
    dm.dst_addr = make_lmem_dma_addr(0x2000);
    auto mbytes = dm.encode();
    ASSERT_EQ(read_bits(mbytes.data(), 96, 32, 5), 1u);
    ASSERT_EQ(read_bits(mbytes.data(), 96, 37, 3), 1u);
    ASSERT_EQ(read_bits(mbytes.data(), 96, 512, 45), make_tagged_addr(4, 0x8000));
    ASSERT_EQ(read_bits(mbytes.data(), 96, 576, 45), make_lmem_dma_addr(0x2000));
}

// Specifically test 64-bit boundary straddling fields in sAR, sSFU, sREDUCE!
TEST_CASE(test_sar_ssfu_sreduce_straddling_bitfields) {
    // sAR has 18-bit strides straddling 64-bit boundaries at bits 306, 378, 432
    ArDesc ar;
    ar.cmd_id_dep = make_op_dep(7);
    ar.tsk_eu_typ = ArEuType::Sub;
    ar.tsk_opd_num = 2;
    ar.opt_res0_prec = TiuPrec::Bf16;
    ar.opt_opd0_prec = TiuPrec::Bf16;
    ar.opt_opd1_prec = TiuPrec::Bf16;
    ar.short_res0_str = ShortStride::UserStride;
    ar.short_opd0_str = ShortStride::UserStride;
    ar.short_opd1_str = ShortStride::UserStride;
    ar.res0_n = 1;
    ar.res0_c = 64;
    ar.res0_h = 128;
    ar.res0_w = 32;
    ar.res0_addr = 0x10900;
    ar.opd0_addr = 0x10900;
    ar.opd1_addr = 0x7900;
    ar.res0_n_str = 0x3A555u;
    ar.res0_c_str = 4096;
    ar.opd0_n_str = 0x2B444u;
    ar.opd0_c_str = 4096;
    ar.opd1_n_str = 0x1C333u;
    ar.opd1_c_str = 128;
    ar.res0_h_str = 32;
    ar.res0_w_str = 1;
    ar.opd0_h_str = 32;
    ar.opt_opd2_sign = 1;
    ar.opd0_w_str = 1;
    ar.opd1_h_str = 1;
    ar.opd1_w_str = 0;

    auto ab = ar.encode();
    ASSERT_EQ(read_bits(ab.data(), 64, 41, 4), 3u);
    ASSERT_EQ(read_bits(ab.data(), 64, 45, 5), 3u); // Sub
    ASSERT_EQ(read_bits(ab.data(), 64, 288, 18), 0x3A555u);
    ASSERT_EQ(read_bits(ab.data(), 64, 306, 18), 4096u);
    ASSERT_EQ(read_bits(ab.data(), 64, 324, 18), 0x2B444u);
    ASSERT_EQ(read_bits(ab.data(), 64, 342, 18), 4096u);
    ASSERT_EQ(read_bits(ab.data(), 64, 360, 18), 0x1C333u);
    ASSERT_EQ(read_bits(ab.data(), 64, 378, 18), 128u);
    ASSERT_EQ(read_bits(ab.data(), 64, 396, 18), 32u);
    ASSERT_EQ(read_bits(ab.data(), 64, 414, 18), 1u);
    ASSERT_EQ(read_bits(ab.data(), 64, 432, 18), 32u);
    ASSERT_EQ(read_bits(ab.data(), 64, 450, 1), 1u);
    ASSERT_EQ(read_bits(ab.data(), 64, 454, 18), 1u);
    ASSERT_EQ(read_bits(ab.data(), 64, 472, 18), 1u);

    // sSFU RSQRT
    SfuDesc sfu;
    sfu.cmd_id_dep = make_op_dep(9);
    sfu.tsk_eu_typ = SfuEuType::Rsqrt;
    sfu.opt_res0_prec = TiuPrec::Fp32;
    sfu.opt_opd0_prec = TiuPrec::Fp32;
    sfu.opd2_n_str = 2; // 3 iterations
    sfu.res0_n = 1;
    sfu.res0_c = 16;
    sfu.res0_h = 1;
    sfu.res0_w = 128;
    sfu.opd1_n = 16;
    sfu.res0_addr = 0x2000;
    sfu.opd0_addr = 0x1000;
    sfu.opd1_addr = 0x4000;
    sfu.opd3_addr = 0x5000;
    auto sb = sfu.encode();
    ASSERT_EQ(read_bits(sb.data(), 64, 41, 4), 9u);
    ASSERT_EQ(read_bits(sb.data(), 64, 45, 5), 17u);
    ASSERT_EQ(read_bits(sb.data(), 64, 70, 2), 2u);
    ASSERT_EQ(read_bits(sb.data(), 64, 144, 16), 16u);
    ASSERT_EQ(read_bits(sb.data(), 64, 160, 32), 0x2000u);
    ASSERT_EQ(read_bits(sb.data(), 64, 384, 32), 0x5000u);

    // sREDUCE has 64-bit tsk_lane_num starting at bit 80 (straddling 64-bit boundary!)
    ReduceDesc red;
    red.cmd_id_dep = make_op_dep(11);
    red.tsk_eu_typ = ReduceEuType::PowerSum;
    red.opt_res0_prec = TiuPrec::Fp32;
    red.opt_opd0_prec = TiuPrec::Bf16;
    red.tsk_lane_num = 0x0123456789ABCDEFULL;
    red.res0_c = 16;
    red.res0_w = 1;
    red.opd0_c = 16;
    red.opd0_w = 1024;
    red.res0_addr = 0x8000;
    red.opd0_addr = 0x4000;
    auto rb = red.encode();
    ASSERT_EQ(read_bits(rb.data(), 48, 41, 4), 11u);
    ASSERT_EQ(read_bits(rb.data(), 48, 45, 5), 4u);
    ASSERT_EQ(read_bits(rb.data(), 48, 80, 64), 0x0123456789ABCDEFULL);
    ASSERT_EQ(read_bits(rb.data(), 48, 256, 16), 1024u);
    ASSERT_EQ(read_bits(rb.data(), 48, 288, 32), 0x8000u);
    ASSERT_EQ(read_bits(rb.data(), 48, 320, 32), 0x4000u);
}

TEST_CASE(test_cmd_buffer_interlock_and_patch_table) {
    MultiCoreCmdBuffer buf;
    buf.emit_all_cores_barrier(0x18);

    for (uint32_t c = 0; c < kCoreNum; ++c) {
        auto& st = buf.core(c);
        ASSERT_EQ(st.bdc_cmd_count(), 2u);
        ASSERT_EQ(st.gdma_cmd_count(), 2u);

        DmaTensorDesc load;
        load.src_addr = make_tagged_addr(7, c * 0x10000ULL);
        load.dst_addr = make_lmem_dma_addr(0x2000);
        st.emit_dma_tensor(load, PatchRole::Weight, PatchRole::None, /*slot_id=*/3);

        st.parallel_begin();
        DmaTensorDesc prefetch;
        prefetch.src_addr = make_tagged_addr(7, c * 0x10000ULL + 0x4000ULL);
        prefetch.dst_addr = make_lmem_dma_addr(0x6000);
        st.emit_dma_tensor(prefetch, PatchRole::Weight, PatchRole::None, /*slot_id=*/3);

        RqDqDesc dq;
        st.emit_rq_dq(dq);
        st.parallel_end();

        // After parallel_end, next DMA must depend on the BDC op emitted inside parallel block!
        DmaTensorDesc store;
        store.src_addr = make_lmem_dma_addr(0x8000);
        store.dst_addr = make_tagged_addr(5, c * 0x200ULL);
        st.emit_dma_tensor(store, PatchRole::None, PatchRole::Output, /*slot_id=*/3);
    }

    buf.finalize();

    // Check 128B alignment and command counts
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        ASSERT_EQ(buf.core(c).bdc_bytes().size() % kCmdAlignBytes, 0u);
        ASSERT_EQ(buf.core(c).gdma_bytes().size() % kCmdAlignBytes, 0u);
        ASSERT_EQ(buf.core(c).bdc_cmd_count(), 4u);  // 2 sys + 1 dq2 + 1 end
        ASSERT_EQ(buf.core(c).gdma_cmd_count(), 6u); // 2 sys + 3 dma + 1 end
    }

    // 4 cores * (2 Weight + 1 Output) = 12 patch slots
    ASSERT_EQ(buf.patch_table().size(), 12u);

    // Patch all Weight slots to Tag 1 with +0x500000 offset delta
    size_t n_patched = buf.patch_addresses(PatchRole::Weight, kTagCoeff, 0x500000ULL, 3);
    ASSERT_EQ(n_patched, 8u);

    for (const auto& slot : buf.patch_table()) {
        uint64_t addr = buf.read_patched_addr(slot);
        if (slot.role == PatchRole::Weight) {
            ASSERT_EQ(extract_tag(addr), kTagCoeff);
            ASSERT_EQ(extract_offset(addr), extract_offset(slot.base_addr45) + 0x500000ULL);
        } else {
            ASSERT_EQ(addr, slot.base_addr45);
        }
    }
}

TEST_CASE(test_multi_fullnet_wire_payload) {
    MultiFullnetRequest req;
    req.inputs = {
        {0x100000000ULL, make_tagged_addr(4, 0), 8192},
        {0x100100000ULL, make_tagged_addr(6, 0), 2097152},
        {0x100400000ULL, make_tagged_addr(7, 0), 8388608},
    };
    req.outputs = {
        {0x100C00000ULL, make_tagged_addr(5, 0), 8192},
    };
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        req.bdc_cmd_addrs[c] = 0x101000000ULL + c * 0x1000ULL;
        req.gdma_cmd_addrs[c] = 0x101100000ULL + c * 0x1000ULL;
        req.cmd_groups[c] = {{28, 24, 0x380, 0x700}};
    }
    auto pay = build_multi_fullnet_payload(req);
    // Per core: 4 + 3*20 + 4 + 1*20 + 16 + 4 + 1*16 + 32 + 4 + 24 = 184B; 4 cores = 736B
    ASSERT_EQ(pay.size(), 4u * 184u);

    int32_t n_in = 0;
    std::memcpy(&n_in, pay.data(), 4);
    ASSERT_EQ(n_in, 3);
    uint64_t in0_user = 0;
    std::memcpy(&in0_user, pay.data() + 4, 8);
    ASSERT_EQ(in0_user, 0x100000000ULL);
}

TEST_CASE(test_core_topology_and_env_parsing) {
    struct ValidCase {
        const char* spec;
        uint32_t start;
        uint32_t count;
        const char* canonical;
    };
    const ValidCase valid_cases[] = {
        {"0", 0, 1, "[0]"},
        {"1", 1, 1, "[1]"},
        {"2", 2, 1, "[2]"},
        {"3", 3, 1, "[3]"},
        {"0,1", 0, 2, "[0,1]"},
        {"1,2", 1, 2, "[1,2]"},
        {"2,3", 2, 2, "[2,3]"},
        {"0,1,2,3", 0, 4, "[0,1,2,3]"},
        {"[2,3]", 2, 2, "[2,3]"},
        {" 0 , 1 ", 0, 2, "[0,1]"},
        {" [ 3 ] ", 3, 1, "[3]"},
    };
    for (const auto& vc : valid_cases) {
        CoreTopology t = parse_core_list(vc.spec);
        ASSERT_EQ(t.core_start, vc.start);
        ASSERT_EQ(t.num_cores, vc.count);
        ASSERT_TRUE(t.explicit_binding);
        ASSERT_TRUE(t.valid());
        ASSERT_EQ(t.hw_base_msg_id(), vc.start * 48u);
        ASSERT_EQ(t.total_engines(), static_cast<uint8_t>(vc.count * 2u));
        ASSERT_EQ(t.to_string(), std::string(vc.canonical));
    }

    const char* invalid_cases[] = {
        "", "   ", "[]", "[ ]",
        "0,2", "1,3", "0,3",
        "0,1,2", "1,2,3",
        "3,2", "1,0", "2,1,0",
        "0,0", "1,1", "2,2",
        "4", "-1", "0,1,2,3,4",
        "0,a", "a", "0,1,", ",0,1", "[0,1", "0,1]", "0,,1", "0 1",
    };
    for (const char* bad : invalid_cases) {
        bool threw = false;
        try {
            (void)parse_core_list(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ASSERT_TRUE(threw);
    }

    for (CoreTopology bad_t : {CoreTopology{0, 0, true}, CoreTopology{0, 3, true},
                               CoreTopology{3, 2, true}, CoreTopology{4, 1, true},
                               CoreTopology{1, 4, true}}) {
        ASSERT_TRUE(!bad_t.valid());
        bool threw = false;
        try {
            validate_core_topology(bad_t);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        ASSERT_TRUE(threw);
    }
}

TEST_CASE(test_ncore_cmd_buffer_and_msgsync_encoding) {
    // 1-core: emit_all_cores_barrier must be a complete NO-OP (0 MsgSync instructions)
    {
        MultiCoreCmdBuffer buf(CoreTopology{3u, 1u, true});
        ASSERT_EQ(buf.num_cores(), 1u);
        ASSERT_EQ(buf.core_start(), 3u);
        ASSERT_EQ(buf.total_engines(), 2u);
        for (uint16_t m = 0x18; m <= 0x40; ++m) {
            buf.emit_all_cores_barrier(m);
        }
        ASSERT_EQ(buf.core(0).bdc_cmd_count(), 0u);
        ASSERT_EQ(buf.core(0).gdma_cmd_count(), 0u);
        buf.finalize();
        // Only ChainEnd (1 BDC + 1 GDMA) on core 0; cores 1..3 remain untouched
        ASSERT_EQ(buf.core(0).bdc_cmd_count(), 1u);
        ASSERT_EQ(buf.core(0).gdma_cmd_count(), 1u);
        for (uint32_t c = 1; c < kCoreNum; ++c) {
            ASSERT_EQ(buf.core(c).bdc_cmd_count(), 0u);
            ASSERT_EQ(buf.core(c).gdma_cmd_count(), 0u);
        }
    }

    // 2-core: cnt == 4, core_start-partitioned high msg_id pools strictly <= 255 and
    // 100% disjoint from tpu-mlir [0..63] AND from each other under both current EVB fw
    // (base=0 on [2,3]) and future fixed fw (base=96 on [2,3])!
    {
        MultiCoreCmdBuffer buf01(CoreTopology{0u, 2u, true});
        MultiCoreCmdBuffer buf12(CoreTopology{1u, 2u, true});
        MultiCoreCmdBuffer buf23(CoreTopology{2u, 2u, true});
        ASSERT_EQ(buf23.num_cores(), 2u);
        ASSERT_EQ(buf23.core_start(), 2u);
        ASSERT_EQ(buf23.total_engines(), 4u);
        for (uint16_t raw = 0x18; raw <= 0x57; ++raw) {
            uint16_t m01 = buf01.map_msg_id(raw);
            uint16_t m12 = buf12.map_msg_id(raw);
            uint16_t m23 = buf23.map_msg_id(raw);
            ASSERT_TRUE(m01 >= 192u && m01 <= 215u);
            ASSERT_TRUE(m12 >= 168u && m12 <= 187u);
            ASSERT_TRUE(m23 >= 136u && m23 <= 155u);
            // Verify <= 255 even with firmware base_msg_id offsets (0/3 on [0,1], 48 on [1,2], 0 or 96 on [2,3])
            ASSERT_TRUE(m01 + 3u <= 255u);
            ASSERT_TRUE(m12 + 48u <= 255u);
            ASSERT_TRUE(m23 + 96u <= 255u);
            // Pairwise disjointness between concurrent [0,1] and [2,3] under both fw base=0 and fw base=96
            ASSERT_TRUE((m01 + 0u) != (m23 + 0u) && (m01 + 3u) != (m23 + 0u));
            ASSERT_TRUE((m01 + 0u) != (m23 + 96u) && (m01 + 3u) != (m23 + 96u));
            // Disjoint from tpu-mlir BModel [0..63]
            ASSERT_TRUE(m01 > 63u && m12 > 63u && m23 > 63u);
        }
        buf23.emit_all_cores_barrier(0x18);
        buf23.emit_all_cores_barrier(0x19);
        buf23.finalize();
        for (uint32_t c = 0; c < 2u; ++c) {
            // 2 barriers * 2 sys ops + 1 ChainEnd = 5
            ASSERT_EQ(buf23.core(c).bdc_cmd_count(), 5u);
            ASSERT_EQ(buf23.core(c).gdma_cmd_count(), 5u);
            const auto& bdc = buf23.core(c).bdc_bytes();
            const auto& gdma = buf23.core(c).gdma_bytes();
            // Verify first barrier BDC SendMsg (offset 0) & WaitMsg (offset 16): cnt=4, msg_id=136 (0x88)
            ASSERT_EQ(read_bits(bdc.data(), 16, 41, 4), 15u);
            ASSERT_EQ(read_bits(bdc.data(), 16, 45, 5), 8u); // SendMsg
            ASSERT_EQ(read_bits(bdc.data(), 16, 64, 10), 136u);
            ASSERT_EQ(read_bits(bdc.data(), 16, 80, 7), 4u);
            ASSERT_EQ(read_bits(bdc.data() + 16, 16, 45, 5), 9u); // WaitMsg
            ASSERT_EQ(read_bits(bdc.data() + 16, 16, 64, 10), 136u);
            ASSERT_EQ(read_bits(bdc.data() + 16, 16, 80, 7), 4u);
            // Verify first barrier GDMA SendMsg (offset 0) & WaitMsg (offset 16): cnt=4, msg_id=136 (0x88)
            ASSERT_EQ(read_bits(gdma.data(), 16, 32, 5), 6u);
            ASSERT_EQ(read_bits(gdma.data(), 16, 37, 3), 3u); // SendMsg
            ASSERT_EQ(read_bits(gdma.data(), 16, 96, 10), 136u);
            ASSERT_EQ(read_bits(gdma.data(), 16, 112, 7), 4u);
            ASSERT_EQ(read_bits(gdma.data() + 16, 16, 37, 3), 4u); // WaitMsg
            ASSERT_EQ(read_bits(gdma.data() + 16, 16, 96, 10), 136u);
            ASSERT_EQ(read_bits(gdma.data() + 16, 16, 112, 7), 4u);
        }
        for (uint32_t c = 2; c < kCoreNum; ++c) {
            ASSERT_EQ(buf23.core(c).bdc_cmd_count(), 0u);
            ASSERT_EQ(buf23.core(c).gdma_cmd_count(), 0u);
        }
    }

    // 4-core: cnt == 8, mapped msg_id strictly in [0x18, 0x2F] (< 48)
    {
        MultiCoreCmdBuffer buf(4u);
        ASSERT_EQ(buf.total_engines(), 8u);
        for (uint16_t raw = 0x18; raw <= 0x57; ++raw) {
            uint16_t mapped = buf.map_msg_id(raw);
            ASSERT_TRUE(mapped >= 0x18u && mapped <= 0x2Fu);
            ASSERT_TRUE(mapped < 48u);
        }
        buf.emit_all_cores_barrier(0x18);
        buf.finalize();
        for (uint32_t c = 0; c < 4u; ++c) {
            const auto& bdc = buf.core(c).bdc_bytes();
            ASSERT_EQ(read_bits(bdc.data(), 16, 64, 10), 0x18u);
            ASSERT_EQ(read_bits(bdc.data(), 16, 80, 7), 8u);
        }
    }

    // Reject invalid width 3
    bool threw = false;
    try {
        MultiCoreCmdBuffer bad(3u);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    ASSERT_TRUE(threw);
}

TEST_CASE(test_multi_fullnet_wire_payload_ncores) {
    for (uint32_t nc : {1u, 2u, 4u}) {
        MultiFullnetRequest req;
        req.num_cores = nc;
        req.inputs = {
            {0x100000000ULL, make_tagged_addr(4, 0), 8192},
            {0x100100000ULL, make_tagged_addr(6, 0), 2097152},
            {0x100400000ULL, make_tagged_addr(7, 0), 8388608},
        };
        req.outputs = {
            {0x100C00000ULL, make_tagged_addr(5, 0), 8192},
        };
        for (uint32_t c = 0; c < nc; ++c) {
            req.bdc_cmd_addrs[c] = 0x101000000ULL + c * 0x1000ULL;
            req.gdma_cmd_addrs[c] = 0x101100000ULL + c * 0x1000ULL;
            req.cmd_groups[c] = {{28, 24, 0x380, 0x700}};
        }
        auto pay = build_multi_fullnet_payload(req);
        ASSERT_EQ(pay.size(), nc * 184u);
    }

    // Reject unsupported num_cores=3
    bool threw = false;
    try {
        MultiFullnetRequest bad;
        bad.num_cores = 3;
        bad.inputs = {{0x1000ULL, make_tagged_addr(4, 0), 64}};
        bad.outputs = {{0x2000ULL, make_tagged_addr(5, 0), 64}};
        for (uint32_t c = 0; c < 3; ++c) bad.cmd_groups[c] = {{1, 1, 128, 128}};
        (void)build_multi_fullnet_payload(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    ASSERT_TRUE(threw);
}

TEST_CASE(test_dma_gather_and_cmp_desc_encoding) {
    // 1. DmaGatherDesc (cmd_type=7, 96B, silicon-verified BM1684X2 regdef.py layout)
    DmaGatherDesc g;
    g.stride_enable = 1;
    g.cmd_id_dep = 42;
    g.src_data_format = DmaFormat::Int32;
    g.src_hstride = 1024;
    g.src_cstride = 256;
    g.dst_cstride = 256;
    g.dst_hstride = 256;
    g.src_csize = 128;
    g.src_hsize = 256;
    g.src_wsize = 256;
    g.dst_csize = 128;
    g.dst_hsize = 1;
    g.dst_wsize = 256;
    g.index_csize = 1;
    g.index_hsize = 1;
    g.src_addr = make_tagged_addr(7, 0x123400ULL);
    g.dst_addr = 0x10000ULL;   // LMEM dst
    g.index_addr = 0x2000ULL;  // LMEM index
    auto gb = g.encode();
    ASSERT_EQ(gb.size(), 96u);
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 1, 1), 1u);       // stride_enable
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 32, 5), 7u);      // cmd_type = DMA_gather
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 41, 4), static_cast<uint64_t>(DmaFormat::Int32));
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 64, 21), 42u);    // cmd_id_dep
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 128, 32), 256u);  // src_cstride
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 160, 16), 1024u); // src_hstride
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 192, 32), 256u);  // dst_cstride
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 224, 16), 256u);  // dst_hstride
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 336, 16), 128u);  // src_csize l16
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 352, 32), 256u);  // src_hsize
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 384, 16), 256u);  // src_wsize
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 400, 16), 128u);  // dst_csize l16
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 416, 32), 1u);    // dst_hsize
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 448, 16), 256u);  // dst_wsize
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 464, 16), 1u);    // index_csize l16
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 480, 32), 1u);    // index_hsize
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 512, 45), make_tagged_addr(7, 0x123400ULL));
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 576, 45), 0x10000ULL);
    ASSERT_EQ(read_bits(gb.data(), gb.size(), 640, 45), 0x2000ULL);

    // CoreCmdStream::emit_dma_gather registers PatchRole::Weight slot and increments cmd_id
    CoreCmdStream cs;
    uint32_t gid = cs.emit_dma_gather(g, PatchRole::Weight, PatchRole::None, 7);
    ASSERT_EQ(gid, 1u);
    ASSERT_EQ(cs.gdma_cmd_count(), 1u);
    ASSERT_EQ(cs.patch_slots().size(), 1u);
    ASSERT_TRUE(cs.patch_slots()[0].role == PatchRole::Weight);
    ASSERT_EQ(cs.patch_slots()[0].slot_id, 7u);
    ASSERT_EQ(cs.patch_slots()[0].is_dst, false);
    ASSERT_EQ(cs.patch_slots()[0].base_addr45, make_tagged_addr(7, 0x123400ULL));

    // 2. CmpDesc (tsk_typ=13, CMP_SE=24, 64B)
    CmpDesc cmp;
    cmp.cmd_short = 1;
    cmp.cmd_id_dep = make_op_dep(3);
    cmp.tsk_eu_typ = CmpEuType::Se;
    cmp.opt_opd0_prec = TiuPrec::Fp32;
    cmp.opt_opd2_prec = TiuPrec::Fp32;
    cmp.opt_opd2_const = 1;
    cmp.opt_opd3_const = 0;
    cmp.opt_opd0_sign = 1;
    cmp.res0_n = 1;
    cmp.res0_c = 1;
    cmp.res0_h = 1;
    cmp.res0_w = 256;
    cmp.res0_addr = 0x1000;
    cmp.res1_addr = 0x1400;
    cmp.opd0_addr = 0x2000;
    cmp.opd1_addr = 0x3000;
    cmp.opd2_addr = 0xFF7FFFFFu; // -FLT_MAX
    cmp.opd3_addr = 0x4000;
    auto cb = cmp.encode();
    ASSERT_EQ(cb.size(), 64u);
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 41, 4), 13u);     // tsk_typ = CMP
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 45, 5), 24u);     // tsk_eu_typ = SE
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 52, 1), 1u);      // opt_opd2_const
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 53, 1), 0u);      // opt_opd3_const
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 176, 16), 256u);  // res0_w
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 192, 32), 0x1000u);
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 224, 32), 0x1400u);
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 256, 32), 0x2000u);
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 288, 32), 0x3000u);
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 320, 32), 0xFF7FFFFFu);
    ASSERT_EQ(read_bits(cb.data(), cb.size(), 352, 32), 0x4000u);

    uint32_t bid = cs.emit_cmp(cmp);
    ASSERT_EQ(bid, 1u);
    ASSERT_EQ(cs.bdc_cmd_count(), 1u);
}

int main() {
    return test_fw::run_all("test_isa");
}
