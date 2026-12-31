#include "cv84x6/isa.hpp"

#include <cassert>
#include <stdexcept>

namespace cv84x6 {

// ============================================================================
// Descriptor Encoders (100% bit-exact to target_cv84x6/regdef.py)
// ============================================================================

std::array<uint8_t, DmaTensorDesc::kSize> DmaTensorDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(intr_en);
    w.set<1, 1>(stride_enable);
    w.set<2, 1>(nchw_copy);
    w.set<3, 1>(cmd_short);
    w.set<32, 5>(cmd_type);
    w.set<37, 3>(static_cast<uint64_t>(sp_func));
    w.set<40, 1>(fill_constant_en);
    w.set<41, 4>(static_cast<uint64_t>(src_data_format));
    w.set<64, 21>(cmd_id_dep);
    w.set<87, 1>(break_point);
    w.set<96, 32>(constant_value);

    w.set<128, 32>(src_nstride);
    w.set<160, 32>(src_cstride);
    w.set<192, 32>(src_hstride);
    w.set<224, 32>(src_wstride);

    w.set<256, 32>(dst_nstride);
    w.set<288, 32>(dst_cstride);
    w.set<320, 32>(dst_hstride);
    w.set<352, 32>(dst_wstride);

    w.set<384, 16>(src_nsize);
    w.set<400, 16>(src_csize);
    w.set<416, 16>(src_hsize);
    w.set<432, 16>(src_wsize);

    w.set<448, 16>(dst_nsize);
    w.set<464, 16>(dst_csize);
    w.set<480, 16>(dst_hsize);
    w.set<496, 16>(dst_wsize);

    w.set<512, 32>(src_addr & 0xFFFFFFFFULL);
    w.set<544, 13>((src_addr >> 32) & 0x1FFFULL);
    w.set<576, 32>(dst_addr & 0xFFFFFFFFULL);
    w.set<608, 13>((dst_addr >> 32) & 0x1FFFULL);

    w.set<640, 1>(reduce_enable);
    w.set<641, 3>(reduce_opcode);
    w.set<644, 1>(reduce_op_sum);
    w.set<656, 16>(scale_const_val);

    w.set<704, 32>(default_lanemask1);
    w.set<736, 32>(default_lanemask2);
    return w.bytes();
}

std::array<uint8_t, DmaMatrixDesc::kSize> DmaMatrixDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(intr_en);
    w.set<1, 1>(stride_enable);
    w.set<2, 1>(nchw_copy);
    w.set<3, 1>(cmd_short);
    w.set<32, 5>(cmd_type);
    w.set<37, 3>(sp_func);
    w.set<40, 1>(fill_constant_en);
    w.set<41, 4>(static_cast<uint64_t>(src_data_format));
    w.set<64, 21>(cmd_id_dep);
    w.set<87, 1>(break_point);
    w.set<96, 32>(constant_value);

    w.set<128, 32>(src_nstride);
    w.set<160, 32>(src_cstride);
    w.set<192, 32>(src_hstride);
    w.set<224, 32>(src_wstride);

    w.set<256, 32>(dst_nstride);
    w.set<288, 32>(dst_cstride);
    w.set<320, 32>(dst_hstride);
    w.set<352, 32>(dst_wstride);

    w.set<384, 16>(src_nsize);
    w.set<400, 16>(src_csize);
    w.set<416, 16>(src_hsize);
    w.set<432, 16>(src_wsize);

    w.set<448, 16>(dst_nsize);
    w.set<464, 16>(dst_csize);
    w.set<480, 16>(dst_hsize);
    w.set<496, 16>(dst_wsize);

    w.set<512, 32>(src_addr & 0xFFFFFFFFULL);
    w.set<544, 13>((src_addr >> 32) & 0x1FFFULL);
    w.set<576, 32>(dst_addr & 0xFFFFFFFFULL);
    w.set<608, 13>((dst_addr >> 32) & 0x1FFFULL);

    w.set<704, 32>(default_lanemask1);
    w.set<736, 32>(default_lanemask2);
    return w.bytes();
}

std::array<uint8_t, DmaGatherDesc::kSize> DmaGatherDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(intr_en);
    w.set<1, 1>(stride_enable);
    w.set<2, 1>(nchw_copy);
    w.set<3, 1>(cmd_short);
    w.set<32, 5>(cmd_type);
    w.set<37, 3>(sp_func);
    w.set<40, 1>(fill_constant_en);
    w.set<41, 4>(static_cast<uint64_t>(src_data_format));
    w.set<64, 21>(cmd_id_dep);
    w.set<87, 1>(break_point);
    w.set<96, 32>(constant_value);

    w.set<128, 32>(src_cstride);
    const uint32_t src_hs_word =
        (static_cast<uint32_t>(src_hstride) & 0xFFFFu) | (src_csize & 0xFFFF0000u);
    w.set<160, 32>(src_hs_word);

    w.set<192, 32>(dst_cstride);
    const uint32_t dst_hs_word =
        (static_cast<uint32_t>(dst_hstride) & 0xFFFFu) | (dst_csize & 0xFFFF0000u);
    w.set<224, 32>(dst_hs_word);

    w.set<256, 32>(index_cstride);
    w.set<288, 32>(start_point);

    w.set<320, 16>((index_csize >> 16) & 0xFFFFu);
    w.set<336, 16>(src_csize & 0xFFFFu);
    w.set<352, 32>(src_hsize);
    w.set<384, 16>(src_wsize);

    w.set<400, 16>(dst_csize & 0xFFFFu);
    w.set<416, 32>(dst_hsize);
    w.set<448, 16>(dst_wsize);

    w.set<464, 16>(index_csize & 0xFFFFu);
    w.set<480, 32>(index_hsize);

    w.set<512, 32>(src_addr & 0xFFFFFFFFULL);
    w.set<544, 13>((src_addr >> 32) & 0x1FFFULL);
    w.set<576, 32>(dst_addr & 0xFFFFFFFFULL);
    w.set<608, 13>((dst_addr >> 32) & 0x1FFFULL);
    w.set<640, 32>(index_addr & 0xFFFFFFFFULL);
    w.set<672, 13>((index_addr >> 32) & 0x1FFFULL);

    w.set<704, 32>(default_lanemask1);
    w.set<736, 32>(default_lanemask2);
    return w.bytes();
}

std::array<uint8_t, DmaGeneralDesc::kSize> DmaGeneralDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(intr_en);
    w.set<1, 1>(stride_enable);
    w.set<2, 1>(nchw_copy);
    w.set<3, 1>(cmd_short);
    w.set<32, 5>(cmd_type);
    w.set<37, 3>(sp_func);
    w.set<40, 1>(fill_constant_en);
    w.set<41, 4>(static_cast<uint64_t>(src_data_format));
    w.set<64, 21>(cmd_id_dep);
    w.set<87, 1>(break_point);
    w.set<96, 32>(constant_value);
    w.set<384, 16>(src_nsize);
    w.set<400, 16>(src_csize);
    w.set<416, 16>(src_hsize);
    w.set<432, 16>(src_wsize & 0xFFFFu);
    w.set<496, 16>((src_wsize >> 16) & 0xFFFFu);
    w.set<512, 45>(src_addr & kAddrMask45);
    w.set<576, 45>(dst_addr & kAddrMask45);
    w.set<704, 32>(default_lanemask1);
    w.set<736, 32>(default_lanemask2);
    return w.bytes();
}

std::array<uint8_t, CdmaSendDesc::kSize> CdmaSendDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(intr_en);
    w.set<1, 1>(stride_enable);
    w.set<2, 1>(nchw_copy);
    w.set<4, 4>(cmd_type);
    w.set<12, 4>(static_cast<uint64_t>(src_data_format));
    w.set<16, 13>((src_addr >> 32) & 0x1FFFULL);
    w.set<29, 3>(psum_op & 0x7u);
    w.set<32, 32>(n_elems);
    w.set<64, 32>(n_elems);  // src_cstride
    w.set<96, 32>(n_elems);  // src_hstride
    w.set<128, 16>(1u);      // src_nsize
    w.set<144, 16>(1u);      // src_csize
    w.set<160, 16>(1u);      // src_hsize
    w.set<192, 32>(n_elems); // src_wsize
    w.set<224, 32>(src_addr & 0xFFFFFFFFULL);
    return w.bytes();
}

std::array<uint8_t, CdmaRecvDesc::kSize> CdmaRecvDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(intr_en);
    w.set<1, 1>(stride_enable);
    w.set<2, 1>(nchw_copy);
    w.set<4, 4>(cmd_type);
    // CV84X6 hardware places dst_data_format at bits [14..11] (fmt << 11)
    w.set<11, 4>(static_cast<uint64_t>(dst_data_format));
    w.set<16, 13>((dst_addr >> 32) & 0x1FFFULL);
    w.set<29, 3>(static_cast<uint64_t>(reduce_op) & 0x7u);
    w.set<32, 32>(n_elems);
    w.set<64, 32>(n_elems);  // dst_cstride
    w.set<96, 32>(n_elems);  // dst_hstride
    w.set<128, 16>(1u);      // dst_nsize
    w.set<144, 16>(1u);      // dst_csize
    w.set<160, 16>(1u);      // dst_hsize
    w.set<192, 32>(n_elems); // dst_wsize
    w.set<224, 32>(dst_addr & 0xFFFFFFFFULL);
    return w.bytes();
}

CdmaSysDesc CdmaSysDesc::nop() {
    CdmaSysDesc d;
    d.cmd_type = 7;
    d.sp_func = CdmaSysSpFunc::Nop;
    return d;
}

CdmaSysDesc CdmaSysDesc::tx_send_msg(uint8_t msg_id, uint8_t cnt) {
    CdmaSysDesc d;
    d.cmd_type = 7;
    d.sp_func = CdmaSysSpFunc::TxSendMsg;
    d.msg_id = msg_id;
    d.msg_cnt = static_cast<uint8_t>(cnt & 0xFu);
    return d;
}

CdmaSysDesc CdmaSysDesc::tx_wait_msg(uint8_t msg_id, uint8_t cnt) {
    CdmaSysDesc d;
    d.cmd_type = 7;
    d.sp_func = CdmaSysSpFunc::TxWaitMsg;
    d.msg_id = msg_id;
    d.msg_cnt = static_cast<uint8_t>(cnt & 0xFu);
    return d;
}

CdmaSysDesc CdmaSysDesc::chain_end() {
    CdmaSysDesc d;
    d.break_point = 1;
    d.cmd_type = 7;
    d.sp_func = CdmaSysSpFunc::ChainEnd;
    return d;
}

std::array<uint8_t, CdmaSysDesc::kSize> CdmaSysDesc::encode() const {
    BitWriter<kSize> w;
    w.set<3, 1>(break_point);
    w.set<4, 4>(cmd_type);
    w.set<8, 4>(static_cast<uint64_t>(sp_func));
    w.set<32, 8>(msg_id);
    w.set<40, 4>(msg_cnt);
    return w.bytes();
}

DmaSysDesc DmaSysDesc::send_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_bdc_id) {
    DmaSysDesc d;
    d.cmd_short = 1;
    d.cmd_type = 6;
    d.sp_func = DmaSysSpFunc::SendMsg;
    d.cmd_id_dep = dep_bdc_id & 0xFFFFFu;
    d.constant_value = (static_cast<uint32_t>(cnt & 0x7Fu) << 16) | (msg_id & 0x1FFu);
    return d;
}

DmaSysDesc DmaSysDesc::wait_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_bdc_id) {
    DmaSysDesc d;
    d.cmd_short = 1;
    d.cmd_type = 6;
    d.sp_func = DmaSysSpFunc::WaitMsg;
    d.cmd_id_dep = dep_bdc_id & 0xFFFFFu;
    d.constant_value = (static_cast<uint32_t>(cnt & 0x7Fu) << 16) | (msg_id & 0x1FFu);
    return d;
}

DmaSysDesc DmaSysDesc::chain_end(uint32_t dep_bdc_id) {
    DmaSysDesc d;
    d.cmd_short = 1;
    d.cmd_type = 6;
    d.sp_func = DmaSysSpFunc::ChainEnd;
    d.cmd_id_dep = dep_bdc_id & 0xFFFFFu;
    d.constant_value = 2; // matches silicon chain_end convention
    return d;
}

std::array<uint8_t, DmaSysDesc::kSize> DmaSysDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(intr_en);
    w.set<1, 1>(stride_enable);
    w.set<2, 1>(nchw_copy);
    w.set<3, 1>(cmd_short);
    w.set<32, 5>(cmd_type);
    w.set<37, 3>(static_cast<uint64_t>(sp_func));
    w.set<40, 1>(fill_constant_en);
    w.set<41, 4>(src_data_format);
    w.set<64, 21>(cmd_id_dep);
    w.set<87, 1>(break_point);
    w.set<96, 32>(constant_value);
    return w.bytes();
}

uint8_t RqDqDesc::encode_dq2_gsize(uint32_t gsize) {
    switch (gsize) {
        case 32:  return 0;
        case 64:  return 1;
        case 128: return 2;
        case 256: return 3;
        default:
            throw std::invalid_argument("Unsupported dq2 group size (must be 32/64/128/256)");
    }
}

std::array<uint8_t, RqDqDesc::kSize> RqDqDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(cmd_short);
    w.set<1, 1>(sym_range);
    w.set<2, 15>(op_code);
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 1>(opt_opd0_sign);
    w.set<51, 1>(opt_res0_sign);
    w.set<52, 3>(static_cast<uint64_t>(opt_res0_prec));
    w.set<56, 3>(short_opd0_str);
    w.set<59, 4>(pwr_step);
    w.set<63, 1>(opt_opd1_const);
    w.set<64, 3>(static_cast<uint64_t>(opt_opd0_prec));
    w.set<67, 6>(opd2_n_str);
    w.set<74, 26>(res0_addr);
    w.set<100, 27>(opd0_addr);
    w.set<127, 1>(intr_en);
    w.set<128, 16>(res0_n);
    w.set<144, 16>(res0_c);
    w.set<160, 16>(res0_h);
    w.set<176, 16>(res0_w);
    w.set<192, 32>(opd1_addr);
    w.set<224, 32>(opd2_addr);
    w.set<256, 32>(res1_addr);
    return w.bytes();
}

std::array<uint8_t, Mm2Desc::kSize> Mm2Desc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(cmd_short);
    w.set<1, 1>(sym_range);
    w.set<2, 1>(opt_opd4_const);
    w.set<3, 1>(opt_opd5_const);
    w.set<4, 1>(opt_relu);
    w.set<5, 1>(opt_rq);
    w.set<6, 3>(static_cast<uint64_t>(opt_opd2_prec));
    w.set<9, 3>(static_cast<uint64_t>(opt_opd1_prec));
    w.set<14, 1>(opt_opd2_sign);
    w.set<15, 2>(op_code);
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 1>(opt_opd0_sign);
    w.set<51, 1>(opt_opd1_sign);
    w.set<52, 3>(static_cast<uint64_t>(opt_res0_prec));
    w.set<55, 1>(opt_res0_sign);
    w.set<56, 3>(opd2_n_str);
    w.set<59, 4>(pwr_step);
    w.set<63, 1>(opt_opd2_const);
    w.set<64, 16>(res0_c);
    w.set<80, 16>(res0_w);
    w.set<96, 16>(opd1_c);
    w.set<112, 16>(opd1_w);
    w.set<128, 3>(static_cast<uint64_t>(opt_opd0_prec));
    w.set<131, 1>(opt_opd0_const);
    w.set<132, 1>(opt_opd1_const);
    w.set<133, 1>(opt_res_add);
    w.set<134, 25>(res0_addr);
    w.set<159, 1>(intr_en);
    w.set<160, 32>(opd0_addr);
    w.set<192, 32>(opd1_addr);
    w.set<224, 32>(opd2_addr);
    return w.bytes();
}

std::array<uint8_t, CwBcDesc::kSize> CwBcDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(cmd_short);
    w.set<1, 16>(op_code);
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 3>(static_cast<uint64_t>(opt_res0_prec));
    w.set<59, 4>(pwr_step);
    w.set<63, 1>(intr_en);
    w.set<64, 16>(res0_n);
    w.set<80, 16>(res0_c);
    w.set<96, 16>(res0_h);
    w.set<112, 16>(res0_w);
    w.set<128, 16>(opd0_c);
    w.set<144, 16>(opd0_w);
    w.set<192, 32>(res0_addr);
    w.set<224, 32>(opd0_addr);
    return w.bytes();
}

std::array<uint8_t, ArDesc::kSize> ArDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(cmd_short);
    w.set<1, 16>(op_code);
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 1>(opt_opd0_const);
    w.set<51, 1>(opt_opd1_const);
    w.set<52, 1>(opt_opd2_const);
    w.set<53, 2>(tsk_opd_num);
    w.set<55, 1>(sym_range);
    w.set<56, 1>(opt_res0_sign);
    w.set<59, 4>(pwr_step);
    w.set<63, 1>(intr_en);
    w.set<64, 3>(static_cast<uint64_t>(opt_res0_prec));
    w.set<67, 3>(static_cast<uint64_t>(opt_opd0_prec));
    w.set<70, 3>(static_cast<uint64_t>(opt_opd1_prec));
    w.set<73, 3>(static_cast<uint64_t>(opt_opd2_prec));
    w.set<76, 1>(opt_opd0_sign);
    w.set<77, 1>(opt_opd1_sign);
    w.set<78, 3>(static_cast<uint64_t>(short_res0_str));
    w.set<81, 3>(static_cast<uint64_t>(short_opd0_str));
    w.set<84, 3>(static_cast<uint64_t>(short_opd1_str));
    w.set<87, 3>(opd2_n_str);
    w.set<96, 16>(res0_n);
    w.set<112, 16>(res0_c);
    w.set<128, 16>(res0_h);
    w.set<144, 16>(res0_w);
    w.set<160, 32>(res0_addr);
    w.set<192, 32>(opd0_addr);
    w.set<224, 32>(opd1_addr);
    w.set<256, 32>(opd2_addr);
    w.set<288, 18>(res0_n_str);
    w.set<306, 18>(res0_c_str);
    w.set<324, 18>(opd0_n_str);
    w.set<342, 18>(opd0_c_str);
    w.set<360, 18>(opd1_n_str);
    w.set<378, 18>(opd1_c_str);
    w.set<396, 18>(res0_h_str);
    w.set<414, 18>(res0_w_str);
    w.set<432, 18>(opd0_h_str);
    w.set<450, 1>(opt_opd2_sign);
    w.set<454, 18>(opd0_w_str);
    w.set<472, 18>(opd1_h_str);
    w.set<490, 18>(opd1_w_str);
    return w.bytes();
}

std::array<uint8_t, SfuDesc::kSize> SfuDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(cmd_short);
    w.set<1, 1>(sym_range);
    w.set<2, 15>(op_code);
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 1>(opt_res0_sign);
    w.set<51, 1>(opt_opd0_sign);
    w.set<59, 4>(pwr_step);
    w.set<63, 1>(intr_en);
    w.set<64, 3>(static_cast<uint64_t>(opt_res0_prec));
    w.set<67, 3>(static_cast<uint64_t>(opt_opd0_prec));
    w.set<70, 2>(opd2_n_str);
    w.set<72, 3>(short_opd1_str);
    w.set<75, 1>(opt_opd1_const);
    w.set<80, 16>(res0_n);
    w.set<96, 16>(res0_c);
    w.set<112, 16>(res0_h);
    w.set<128, 16>(res0_w);
    w.set<144, 16>(opd1_n);
    w.set<160, 32>(res0_addr);
    w.set<192, 32>(opd0_addr);
    w.set<224, 32>(opd1_addr);
    w.set<256, 32>(res1_addr);
    w.set<288, 32>(opd2_addr);
    w.set<320, 16>(opd1_n_str);
    w.set<336, 16>(opd1_c_str);
    w.set<352, 16>(opd1_h_str);
    w.set<368, 16>(opd1_w_str);
    w.set<384, 32>(opd3_addr);
    return w.bytes();
}

std::array<uint8_t, ReduceDesc::kSize> ReduceDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(cmd_short);
    w.set<1, 1>(sym_range);
    w.set<2, 15>(op_code);
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 1>(opt_res0_sign);
    w.set<60, 4>(pwr_step);
    w.set<64, 1>(intr_en);
    w.set<65, 1>(opt_relu);
    w.set<66, 1>(opt_opd0_sign);
    w.set<67, 3>(static_cast<uint64_t>(opt_res0_prec));
    w.set<70, 3>(static_cast<uint64_t>(opt_opd0_prec));
    w.set<73, 1>(opt_opd0_const);
    w.set<74, 3>(static_cast<uint64_t>(short_res0_str));
    w.set<77, 3>(static_cast<uint64_t>(short_opd0_str));
    w.set<80, 64>(tsk_lane_num);
    w.set<144, 16>(res0_n);
    w.set<160, 16>(res0_c);
    w.set<176, 16>(res0_h);
    w.set<192, 16>(res0_w);
    w.set<208, 16>(opd0_n);
    w.set<224, 16>(opd0_c);
    w.set<240, 16>(opd0_h);
    w.set<256, 16>(opd0_w);
    w.set<288, 32>(res0_addr);
    w.set<320, 32>(opd0_addr);
    return w.bytes();
}

std::array<uint8_t, CmpDesc::kSize> CmpDesc::encode() const {
    BitWriter<kSize> w;
    w.set<0, 1>(cmd_short);
    w.set<1, 1>(sym_range);
    w.set<2, 15>(op_code);
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 1>(opt_opd0_const);
    w.set<51, 1>(opt_opd1_const);
    w.set<52, 1>(opt_opd2_const);
    w.set<53, 1>(opt_opd3_const);
    w.set<59, 4>(pwr_step);
    w.set<63, 1>(intr_en);
    w.set<64, 3>(static_cast<uint64_t>(opt_opd0_prec));
    w.set<67, 3>(static_cast<uint64_t>(opt_opd2_prec));
    w.set<70, 3>(static_cast<uint64_t>(short_opd0_str));
    w.set<73, 3>(static_cast<uint64_t>(short_opd1_str));
    w.set<126, 1>(opt_opd2_sign);
    w.set<127, 1>(opt_opd0_sign);
    w.set<128, 16>(res0_n);
    w.set<144, 16>(res0_c);
    w.set<160, 16>(res0_h);
    w.set<176, 16>(res0_w);
    w.set<192, 32>(res0_addr);
    w.set<224, 32>(res1_addr);
    w.set<256, 32>(opd0_addr);
    w.set<288, 32>(opd1_addr);
    w.set<320, 32>(opd2_addr);
    w.set<352, 32>(opd3_addr);
    w.set<384, 16>(opd1_n_str);
    w.set<400, 16>(opd1_c_str);
    w.set<416, 16>(opd1_h_str);
    w.set<432, 16>(opd1_w_str);
    return w.bytes();
}

TiuSysDesc TiuSysDesc::send_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_gdma_id) {
    TiuSysDesc d;
    d.tsk_typ = 15;
    d.tsk_eu_typ = SysEuType::SendMsg;
    d.cmd_id_dep = dep_gdma_id & 0xFFFFFu;
    d.imm = (static_cast<uint64_t>(cnt & 0x7Fu) << 16) | (msg_id & 0x1FFu);
    return d;
}

TiuSysDesc TiuSysDesc::wait_msg(uint16_t msg_id, uint8_t cnt, uint32_t dep_gdma_id) {
    TiuSysDesc d;
    d.tsk_typ = 15;
    d.tsk_eu_typ = SysEuType::WaitMsg;
    d.cmd_id_dep = dep_gdma_id & 0xFFFFFu;
    d.imm = (static_cast<uint64_t>(cnt & 0x7Fu) << 16) | (msg_id & 0x1FFu);
    return d;
}

TiuSysDesc TiuSysDesc::end(uint32_t dep_gdma_id) {
    TiuSysDesc d;
    d.tsk_typ = 15;
    d.tsk_eu_typ = SysEuType::End;
    d.cmd_id_dep = dep_gdma_id & 0xFFFFFu;
    d.imm = 2; // matches silicon system.end convention
    return d;
}

std::array<uint8_t, TiuSysDesc::kSize> TiuSysDesc::encode() const {
    BitWriter<kSize> w;
    w.set<17, 23>(cmd_id_dep);
    w.set<40, 1>(dbg_mode);
    w.set<41, 4>(tsk_typ);
    w.set<45, 5>(static_cast<uint64_t>(tsk_eu_typ));
    w.set<50, 2>(reg_vld);
    w.set<52, 7>(reg_idx);
    w.set<59, 4>(pwr_step);
    w.set<63, 1>(intr_en);
    w.set<64, 64>(imm);
    return w.bytes();
}

// ============================================================================
// CoreCmdStream
// ============================================================================

uint8_t* CoreCmdStream::alloc_bdc_bytes(size_t n) {
    if (ext_bdc_ != nullptr) {
        if (ext_bdc_len_ + n > ext_bdc_cap_) {
            throw std::out_of_range("CoreCmdStream: external BDC buffer overflow");
        }
        uint8_t* dst = ext_bdc_ + ext_bdc_len_;
        ext_bdc_len_ += n;
        return dst;
    }
    const size_t off = bdc_buf_.size();
    bdc_buf_.resize(off + n);
    return bdc_buf_.data() + off;
}

uint8_t* CoreCmdStream::alloc_gdma_bytes(size_t n) {
    if (ext_gdma_ != nullptr) {
        if (ext_gdma_len_ + n > ext_gdma_cap_) {
            throw std::out_of_range("CoreCmdStream: external GDMA buffer overflow");
        }
        uint8_t* dst = ext_gdma_ + ext_gdma_len_;
        ext_gdma_len_ += n;
        return dst;
    }
    const size_t off = gdma_buf_.size();
    gdma_buf_.resize(off + n);
    return gdma_buf_.data() + off;
}

void CoreCmdStream::parallel_begin() {
    assert(!in_parallel_ && "Nested parallel_begin() is not supported");
    assert(!finalized_);
    in_parallel_ = true;
    par_start_bdc_id_ = bdc_id_;
    par_start_gdma_id_ = gdma_id_;
}

void CoreCmdStream::parallel_end() {
    assert(in_parallel_ && "parallel_end() without parallel_begin()");
    in_parallel_ = false;
}

uint32_t CoreCmdStream::emit_rq_dq(RqDqDesc desc, bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_gdma_dep_for_bdc());
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_mm2(Mm2Desc desc, bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_gdma_dep_for_bdc());
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_cw_bc(CwBcDesc desc, bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_gdma_dep_for_bdc());
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_ar(ArDesc desc, bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_gdma_dep_for_bdc());
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_sfu(SfuDesc desc, bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_gdma_dep_for_bdc());
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_reduce(ReduceDesc desc, bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_gdma_dep_for_bdc());
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_cmp(CmpDesc desc, bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_gdma_dep_for_bdc());
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_tiu_sys(TiuSysDesc desc) {
    assert(!finalized_);
    append_bdc(desc.encode());
    return bdc_id_;
}

uint32_t CoreCmdStream::emit_dma_tensor(DmaTensorDesc desc,
                                        PatchRole src_role,
                                        PatchRole dst_role,
                                        uint32_t slot_id,
                                        bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_bdc_dep_for_gdma());
    uint32_t byte_off = static_cast<uint32_t>(gdma_size());
    if (src_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/false, src_role, slot_id, desc.src_addr & kAddrMask45
        });
    }
    if (dst_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/true, dst_role, slot_id, desc.dst_addr & kAddrMask45
        });
    }
    append_gdma(desc.encode());
    return gdma_id_;
}

uint32_t CoreCmdStream::emit_dma_matrix(DmaMatrixDesc desc,
                                        PatchRole src_role,
                                        PatchRole dst_role,
                                        uint32_t slot_id,
                                        bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_bdc_dep_for_gdma());
    uint32_t byte_off = static_cast<uint32_t>(gdma_size());
    if (src_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/false, src_role, slot_id, desc.src_addr & kAddrMask45
        });
    }
    if (dst_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/true, dst_role, slot_id, desc.dst_addr & kAddrMask45
        });
    }
    append_gdma(desc.encode());
    return gdma_id_;
}

uint32_t CoreCmdStream::emit_dma_gather(DmaGatherDesc desc,
                                        PatchRole src_role,
                                        PatchRole dst_role,
                                        uint32_t slot_id,
                                        bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_bdc_dep_for_gdma());
    uint32_t byte_off = static_cast<uint32_t>(gdma_size());
    if (src_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/false, src_role, slot_id, desc.src_addr & kAddrMask45
        });
    }
    if (dst_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/true, dst_role, slot_id, desc.dst_addr & kAddrMask45
        });
    }
    append_gdma(desc.encode());
    return gdma_id_;
}

uint32_t CoreCmdStream::emit_dma_general(DmaGeneralDesc desc,
                                         PatchRole src_role,
                                         PatchRole dst_role,
                                         uint32_t slot_id,
                                         bool keep_dep) {
    assert(!finalized_);
    if (!keep_dep) desc.cmd_id_dep = make_op_dep(current_bdc_dep_for_gdma());
    uint32_t byte_off = static_cast<uint32_t>(gdma_size());
    if (src_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/false, src_role, slot_id, desc.src_addr & kAddrMask45
        });
    }
    if (dst_role != PatchRole::None) {
        patch_slots_.push_back(PatchSlot{
            core_id_, byte_off, /*is_dst=*/true, dst_role, slot_id, desc.dst_addr & kAddrMask45
        });
    }
    append_gdma(desc.encode());
    return gdma_id_;
}

uint32_t CoreCmdStream::emit_dma_sys(DmaSysDesc desc) {
    assert(!finalized_);
    append_gdma(desc.encode());
    return gdma_id_;
}

void CoreCmdStream::emit_msg_sync(uint16_t msg_id, uint8_t total_engines) {
    assert(!in_parallel_ && "emit_msg_sync must be called outside parallel block");
    assert(!finalized_);
    // Matches silicon-verified CV84X6 interlock sequence:
    //   BDC send_msg(dep = current gdma_id)       -> bdc_id + 1
    //   DMA send_msg(dep = new bdc_id)            -> gdma_id + 1
    //   BDC wait_msg(dep = new gdma_id)           -> bdc_id + 2
    //   DMA wait_msg(dep = new bdc_id)            -> gdma_id + 2
    uint32_t cur_gdma = gdma_id_;
    uint32_t b_send = emit_tiu_sys(TiuSysDesc::send_msg(msg_id, total_engines, cur_gdma));
    uint32_t g_send = emit_dma_sys(DmaSysDesc::send_msg(msg_id, total_engines, b_send));
    uint32_t b_wait = emit_tiu_sys(TiuSysDesc::wait_msg(msg_id, total_engines, g_send));
    emit_dma_sys(DmaSysDesc::wait_msg(msg_id, total_engines, b_wait));
}

void CoreCmdStream::emit_gdma_msg_sync(uint16_t msg_id, uint8_t total_engines) {
    assert(!in_parallel_ && "emit_gdma_msg_sync must be called outside parallel block");
    assert(!finalized_);
    const uint32_t cur_bdc = bdc_id_;
    emit_dma_sys(DmaSysDesc::send_msg(msg_id, total_engines, cur_bdc));
    emit_dma_sys(DmaSysDesc::wait_msg(msg_id, total_engines, cur_bdc));
}

void CoreCmdStream::append_template(const CoreCmdTemplate& tpl,
                                    const uint8_t* tags,
                                    const uint64_t* bases) {
    assert(!finalized_);
    assert(!in_parallel_);
    const uint32_t base_bdc_id = bdc_id_;
    const uint32_t base_gdma_id = gdma_id_;

    if (!tpl.bdc_bytes.empty()) {
        uint8_t* bp = alloc_bdc_bytes(tpl.bdc_bytes.size());
        std::memcpy(bp, tpl.bdc_bytes.data(), tpl.bdc_bytes.size());
        if (base_gdma_id != 0) {
            constexpr uint64_t kDepMask = 0xFFFFFULL << 17;
            for (uint32_t off : tpl.bdc_dep_offs) {
                uint64_t w = 0;
                std::memcpy(&w, bp + off, sizeof(w));
                const uint32_t new_dep = (static_cast<uint32_t>((w >> 17) & 0xFFFFFu) + base_gdma_id) & 0xFFFFFu;
                w = (w & ~kDepMask) | (static_cast<uint64_t>(new_dep) << 17);
                std::memcpy(bp + off, &w, sizeof(w));
            }
        }
        bdc_id_ += tpl.bdc_count;
    }

    if (!tpl.gdma_bytes.empty()) {
        uint8_t* gp = alloc_gdma_bytes(tpl.gdma_bytes.size());
        std::memcpy(gp, tpl.gdma_bytes.data(), tpl.gdma_bytes.size());
        if (base_bdc_id != 0) {
            for (uint32_t off : tpl.gdma_dep_offs) {
                uint32_t w = 0;
                std::memcpy(&w, gp + off + 8u, sizeof(w));
                const uint32_t new_dep = ((w & 0xFFFFFu) + base_bdc_id) & 0xFFFFFu;
                w = (w & ~0xFFFFFu) | new_dep;
                std::memcpy(gp + off + 8u, &w, sizeof(w));
            }
        }
        for (const auto& r : tpl.relocs) {
            const size_t addr_off = static_cast<size_t>(r.gdma_byte_off) + 64u + 8u * r.address_word;
            uint64_t w = 0;
            std::memcpy(&w, gp + addr_off, sizeof(w));
            const uint64_t addr = make_tagged_addr(tags[r.base_kind], bases[r.base_kind] + r.rel_off);
            w = (w & ~kAddrMask45) | (addr & kAddrMask45);
            std::memcpy(gp + addr_off, &w, sizeof(w));
        }
        gdma_id_ += tpl.gdma_count;
    }
}

AppendableCoreTemplate CoreCmdStream::extract_appendable_template() const {
    assert(!finalized_);
    assert(record_cmd_offsets_ && "extract_appendable_template requires set_record_cmd_offsets(true)");
    AppendableCoreTemplate out;
    out.bdc_bytes = bdc_bytes();
    out.gdma_bytes = gdma_bytes();
    out.bdc_count = bdc_id_;
    out.gdma_count = gdma_id_;

    out.bdc_dep_offs.reserve(bdc_cmd_offsets_.size());
    for (uint32_t off : bdc_cmd_offsets_) {
        uint64_t w = 0;
        std::memcpy(&w, out.bdc_bytes.data() + off, sizeof(w));
        const uint32_t tsk_typ = static_cast<uint32_t>((w >> 41) & 0xFu);
        if (tsk_typ == 15u) {
            const uint32_t eu_typ = static_cast<uint32_t>((w >> 45) & 0x1Fu);
            if (eu_typ == static_cast<uint32_t>(SysEuType::SendMsg) ||
                eu_typ == static_cast<uint32_t>(SysEuType::WaitMsg)) {
                out.bdc_sys_dep_offs.push_back(off);
            }
        } else {
            const uint32_t dep21 = static_cast<uint32_t>((w >> 17) & 0x1FFFFFu);
            if ((dep21 & kCmdIdDepEnable) != 0u) {
                out.bdc_dep_offs.push_back(off);
            } else if (dep21 == 0u) {
                out.bdc_zero_dep_offs.push_back(off);
            }
        }
    }

    out.gdma_dep_offs.reserve(gdma_cmd_offsets_.size());
    for (uint32_t off : gdma_cmd_offsets_) {
        const uint8_t b4 = out.gdma_bytes[off + 4u];
        const uint8_t cmd_type = static_cast<uint8_t>(b4 & 0x1Fu);
        const uint8_t sp_func = static_cast<uint8_t>((b4 >> 5) & 0x7u);
        uint32_t w_dep = 0;
        std::memcpy(&w_dep, out.gdma_bytes.data() + off + 8u, sizeof(w_dep));
        if (cmd_type == 6u) {
            if (sp_func == static_cast<uint8_t>(DmaSysSpFunc::SendMsg) ||
                sp_func == static_cast<uint8_t>(DmaSysSpFunc::WaitMsg)) {
                out.gdma_sys_dep_offs.push_back(off);
            }
        } else {
            const uint32_t dep21 = w_dep & 0x1FFFFFu;
            if ((dep21 & kCmdIdDepEnable) != 0u) {
                out.gdma_dep_offs.push_back(off);
            } else if (dep21 == 0u) {
                out.gdma_zero_dep_offs.push_back(off);
            }
        }
    }
    return out;
}

uint8_t* CoreCmdStream::append_appendable_template(const AppendableCoreTemplate& tpl) {
    assert(!finalized_);
    assert(!in_parallel_);
    const uint32_t base_bdc_id = bdc_id_;
    const uint32_t base_gdma_id = gdma_id_;

    if (!tpl.bdc_bytes.empty()) {
        uint8_t* bp = alloc_bdc_bytes(tpl.bdc_bytes.size());
        std::memcpy(bp, tpl.bdc_bytes.data(), tpl.bdc_bytes.size());
        if (base_gdma_id != 0u) {
            constexpr uint64_t kDep20Mask = 0xFFFFFULL << 17;
            constexpr uint64_t kDep21Mask = 0x1FFFFFULL << 17;
            for (uint32_t off : tpl.bdc_dep_offs) {
                uint64_t w = 0;
                std::memcpy(&w, bp + off, sizeof(w));
                const uint32_t new_dep =
                    (static_cast<uint32_t>((w >> 17) & 0xFFFFFu) + base_gdma_id) & 0xFFFFFu;
                w = (w & ~kDep20Mask) | (static_cast<uint64_t>(new_dep) << 17);
                std::memcpy(bp + off, &w, sizeof(w));
            }
            const uint64_t zero_dep_bits = static_cast<uint64_t>(make_op_dep(base_gdma_id)) << 17;
            for (uint32_t off : tpl.bdc_zero_dep_offs) {
                uint64_t w = 0;
                std::memcpy(&w, bp + off, sizeof(w));
                w = (w & ~kDep21Mask) | zero_dep_bits;
                std::memcpy(bp + off, &w, sizeof(w));
            }
            for (uint32_t off : tpl.bdc_sys_dep_offs) {
                uint64_t w = 0;
                std::memcpy(&w, bp + off, sizeof(w));
                const uint32_t new_dep =
                    (static_cast<uint32_t>((w >> 17) & 0xFFFFFu) + base_gdma_id) & 0xFFFFFu;
                w = (w & ~kDep20Mask) | (static_cast<uint64_t>(new_dep) << 17);
                std::memcpy(bp + off, &w, sizeof(w));
            }
        }
        bdc_id_ += tpl.bdc_count;
    }

    uint8_t* gp = nullptr;
    if (!tpl.gdma_bytes.empty()) {
        gp = alloc_gdma_bytes(tpl.gdma_bytes.size());
        std::memcpy(gp, tpl.gdma_bytes.data(), tpl.gdma_bytes.size());
        if (base_bdc_id != 0u) {
            for (uint32_t off : tpl.gdma_dep_offs) {
                uint32_t w = 0;
                std::memcpy(&w, gp + off + 8u, sizeof(w));
                const uint32_t new_dep = ((w & 0xFFFFFu) + base_bdc_id) & 0xFFFFFu;
                w = (w & ~0xFFFFFu) | new_dep;
                std::memcpy(gp + off + 8u, &w, sizeof(w));
            }
            const uint32_t zero_dep_bits = make_op_dep(base_bdc_id);
            for (uint32_t off : tpl.gdma_zero_dep_offs) {
                uint32_t w = 0;
                std::memcpy(&w, gp + off + 8u, sizeof(w));
                w = (w & ~0x1FFFFFu) | zero_dep_bits;
                std::memcpy(gp + off + 8u, &w, sizeof(w));
            }
            for (uint32_t off : tpl.gdma_sys_dep_offs) {
                uint32_t w = 0;
                std::memcpy(&w, gp + off + 8u, sizeof(w));
                const uint32_t new_dep = ((w & 0xFFFFFu) + base_bdc_id) & 0xFFFFFu;
                w = (w & ~0xFFFFFu) | new_dep;
                std::memcpy(gp + off + 8u, &w, sizeof(w));
            }
        }
        gdma_id_ += tpl.gdma_count;
    }
    return gp;
}

void CoreCmdStream::finalize() {
    if (finalized_) return;
    assert(!in_parallel_);
    emit_tiu_sys(TiuSysDesc::end(0));
    emit_dma_sys(DmaSysDesc::chain_end(0));

    const size_t cur_bdc = bdc_size();
    const size_t padded_bdc = align_up_sz(cur_bdc, kCmdAlignBytes);
    if (padded_bdc > cur_bdc) {
        uint8_t* pad = alloc_bdc_bytes(padded_bdc - cur_bdc);
        std::memset(pad, 0, padded_bdc - cur_bdc);
    }
    const size_t cur_gdma = gdma_size();
    const size_t padded_gdma = align_up_sz(cur_gdma, kCmdAlignBytes);
    if (padded_gdma > cur_gdma) {
        uint8_t* pad = alloc_gdma_bytes(padded_gdma - cur_gdma);
        std::memset(pad, 0, padded_gdma - cur_gdma);
    }
    finalized_ = true;
}

// ============================================================================
// CdmaCmdStream
// ============================================================================

uint32_t CdmaCmdStream::emit_sys(CdmaSysDesc desc) {
    assert(!finalized_);
    append(desc.encode());
    return cmd_count_;
}

uint32_t CdmaCmdStream::emit_send(const CdmaSendDesc& desc) {
    assert(!finalized_);
    append(desc.encode());
    return cmd_count_;
}

uint32_t CdmaCmdStream::emit_recv(const CdmaRecvDesc& desc) {
    assert(!finalized_);
    append(desc.encode());
    return cmd_count_;
}

void CdmaCmdStream::finalize() {
    if (finalized_) return;
    emit_sys(CdmaSysDesc::chain_end());
    const size_t cur = buf_.size();
    const size_t padded = align_up_sz(cur, kCmdAlignBytes);
    if (padded > cur) {
        buf_.resize(padded, 0);
    }
    finalized_ = true;
}

// ============================================================================
// MultiCoreCmdBuffer
// ============================================================================

MultiCoreCmdBuffer::MultiCoreCmdBuffer(uint32_t num_cores, uint32_t core_start)
    : MultiCoreCmdBuffer(CoreTopology{core_start, num_cores, false}) {}

MultiCoreCmdBuffer::MultiCoreCmdBuffer(const CoreTopology& topo)
    : topo_(topo),
      cores_{CoreCmdStream(0), CoreCmdStream(1), CoreCmdStream(2), CoreCmdStream(3)} {
    validate_core_topology(topo_);
}

uint16_t MultiCoreCmdBuffer::map_msg_id(uint16_t raw_msg_id) const {
    const uint16_t idx = (raw_msg_id >= 0x18u)
                             ? static_cast<uint16_t>(raw_msg_id - 0x18u)
                             : raw_msg_id;
    if (topo_.num_cores == 2u) {
        // CV84X6 hardware MsgSync table has 256 slots [0..255] (hw_id = base_msg_id + cmd_msg_id).
        // Real silicon findings on CV84X6 EVB (SophonSDK 2.4):
        //   1. tpu-mlir static BModels (e.g., qwen3.5-9b-2core with embedded libbm1684x2_kernel_module.so)
        //      use logical msg_ids [24..25] with base_msg_id=0 or 3 (hw [24..28] on [0,1]).
        //   2. libsophon's libfirmware_core.so (set_tpu_groupset_info) has a loop-bound bug
        //      (for i = start; i < block_num*group_num) that sets base_msg_id=0 on [2,3] instead of 96!
        // Partition each 2-core slice into a dedicated high-range slot pool that stays strictly <= 255
        // AND stays 100% disjoint from tpu-mlir [0..63] AND from every other concurrent 2-core slice
        // under BOTH current EVB firmware (base=0 on [2,3]) and future fixed firmware (base=96 on [2,3]):
        //   - core_start == 0 ([0,1]): [192..215] (24 slots) -> hw [192..218]
        //   - core_start == 1 ([1,2]): [168..187] (20 slots) -> hw [216..235] (base=48) or [168..193]
        //   - core_start == 2 ([2,3]): [136..155] (20 slots) -> hw [136..155] (base=0) or [232..251] (base=96)
        if (topo_.core_start == 0u) {
            return static_cast<uint16_t>(192u + (idx % 24u));
        }
        if (topo_.core_start == 1u) {
            return static_cast<uint16_t>(168u + (idx % 20u));
        }
        return static_cast<uint16_t>(136u + (idx % 20u));
    }
    // 4-core (or 1-core fallback): keep normal 8-engine barrier msg_id in [0x18..0x29] (18 slots)
    // so [0x2A..0x2F] remain exclusively reserved for C2C GDMA-only (cnt=4) & CDMA (cnt=2) sync.
    return static_cast<uint16_t>(0x18u + (idx % 18u));
}

void MultiCoreCmdBuffer::emit_all_cores_barrier(uint16_t msg_id) {
    if (topo_.num_cores == 1u) {
        // Single-core mode: emit ZERO global MsgSync instructions (0 hardware slots touched).
        // Intra-core BDC<->GDMA ordering is fully enforced by hardware cmd_id_dep interlocking.
        return;
    }
    const uint8_t engines = topo_.total_engines(); // 4 for 2-core, 8 for 4-core
    const uint16_t mapped_id = map_msg_id(msg_id);
    for (uint32_t c = 0; c < topo_.num_cores; ++c) {
        cores_[c].emit_msg_sync(mapped_id, engines);
    }
}

void MultiCoreCmdBuffer::emit_gdma_only_barrier(uint16_t msg_id) {
    if (topo_.num_cores == 1u) return;
    const uint8_t engines = static_cast<uint8_t>(topo_.num_cores);
    for (uint32_t c = 0; c < topo_.num_cores; ++c) {
        cores_[c].emit_gdma_msg_sync(msg_id, engines);
    }
}

void MultiCoreCmdBuffer::finalize() {
    if (finalized_) return;
    patch_table_.clear();
    for (uint32_t c = 0; c < topo_.num_cores; ++c) {
        cores_[c].finalize();
        const auto& slots = cores_[c].patch_slots();
        patch_table_.insert(patch_table_.end(), slots.begin(), slots.end());
    }
    if (!cdma_.empty()) {
        cdma_.finalize();
    }
    finalized_ = true;
}

size_t MultiCoreCmdBuffer::patch_addresses(PatchRole role, uint8_t new_tag,
                                           uint64_t offset_delta,
                                           int32_t slot_id_filter) {
    size_t patched = 0;
    for (const auto& s : patch_table_) {
        if (s.role != role) continue;
        if (slot_id_filter >= 0 && static_cast<int32_t>(s.slot_id) != slot_id_filter) continue;
        auto& gbuf = cores_[s.core_id].mutable_gdma_bytes();
        assert(s.gdma_byte_offset + DmaTensorDesc::kSize <= gbuf.size());
        uint64_t new_off = extract_offset(s.base_addr45) + offset_delta;
        uint8_t tag = (new_tag == kKeepExistingTag) ? extract_tag(s.base_addr45) : new_tag;
        uint64_t new_addr = make_tagged_addr(tag, new_off);
        size_t bit_off = s.is_dst ? DmaTensorDesc::kDstAddrBitOffset
                                  : DmaTensorDesc::kSrcAddrBitOffset;
        write_bits(gbuf.data() + s.gdma_byte_offset, DmaTensorDesc::kSize, bit_off, 45, new_addr);
        patched++;
    }
    return patched;
}

uint64_t MultiCoreCmdBuffer::read_patched_addr(const PatchSlot& slot) const {
    const auto& gbuf = cores_[slot.core_id].gdma_bytes();
    assert(slot.gdma_byte_offset + DmaTensorDesc::kSize <= gbuf.size());
    size_t bit_off = slot.is_dst ? DmaTensorDesc::kDstAddrBitOffset
                                 : DmaTensorDesc::kSrcAddrBitOffset;
    return read_bits(gbuf.data() + slot.gdma_byte_offset, DmaTensorDesc::kSize, bit_off, 45);
}

} // namespace cv84x6
