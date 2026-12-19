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

int main() {
    return test_fw::run_all("test_isa");
}
