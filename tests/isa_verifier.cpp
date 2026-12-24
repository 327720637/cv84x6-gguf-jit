#include "isa_verifier.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <sstream>
#include <unordered_map>

namespace cv84x6 {

uint32_t tiu_prec_bits(TiuPrec p) {
    switch (p) {
        case TiuPrec::Int4:
        case TiuPrec::Fp4:
            return 4u;
        case TiuPrec::Int8:
        case TiuPrec::Fp8:
            return 8u;
        case TiuPrec::Bf16:
        case TiuPrec::Int16:
            return 16u;
        case TiuPrec::Fp32:
        case TiuPrec::Int32:
            return 32u;
    }
    return 8u;
}

uint32_t dma_format_bits(DmaFormat f) {
    switch (f) {
        case DmaFormat::Int4:
            return 4u;
        case DmaFormat::Int8:
        case DmaFormat::Fp8:
            return 8u;
        case DmaFormat::Fp16:
        case DmaFormat::Bf16:
        case DmaFormat::Int16:
            return 16u;
        case DmaFormat::Fp32:
        case DmaFormat::Int32:
            return 32u;
    }
    return 8u;
}

namespace {

inline uint32_t bdc_size_for_type(uint8_t tsk_typ, BdcKind& kind) {
    switch (tsk_typ) {
        case 2:  kind = BdcKind::Mm2;    return Mm2Desc::kSize;
        case 3:  kind = BdcKind::Ar;     return ArDesc::kSize;
        case 4:  kind = BdcKind::RqDq;   return RqDqDesc::kSize;
        case 5:  kind = BdcKind::CwBc;   return CwBcDesc::kSize;
        case 9:  kind = BdcKind::Sfu;    return SfuDesc::kSize;
        case 11: kind = BdcKind::Reduce; return ReduceDesc::kSize;
        case 13: kind = BdcKind::Cmp;    return CmpDesc::kSize;
        case 15: kind = BdcKind::Sys;    return TiuSysDesc::kSize;
        default: kind = BdcKind::Unknown; return 0u;
    }
}

inline uint32_t gdma_size_for_type(uint8_t cmd_type, GdmaKind& kind) {
    switch (cmd_type) {
        case 0:  kind = GdmaKind::Tensor;  return DmaTensorDesc::kSize;
        case 1:  kind = GdmaKind::Matrix;  return DmaMatrixDesc::kSize;
        case 3:  kind = GdmaKind::General; return DmaGeneralDesc::kSize;
        case 6:  kind = GdmaKind::Sys;     return DmaSysDesc::kSize;
        case 7:  kind = GdmaKind::Gather;  return DmaGatherDesc::kSize;
        default: kind = GdmaKind::Unknown; return 0u;
    }
}

inline uint32_t cdma_size_for_type(uint8_t cmd_type, CdmaKind& kind) {
    switch (cmd_type) {
        case 0:  kind = CdmaKind::Send;    return CdmaSendDesc::kSize;
        case 4:  kind = CdmaKind::Recv;    return CdmaRecvDesc::kSize;
        case 7:  kind = CdmaKind::Sys;     return CdmaSysDesc::kSize;
        default: kind = CdmaKind::Unknown; return 0u;
    }
}

inline bool is_l2_sram_span_valid(uint64_t addr, uint64_t n_bytes) {
    if (n_bytes == 0ULL) return true;
    if (addr < kL2SramBaseAddr) return false;
    const uint64_t rel = addr - kL2SramBaseAddr;
    return rel <= kL2SramSizeBytes && n_bytes <= (kL2SramSizeBytes - rel);
}

inline uint32_t eu_elems_from_bits(uint32_t bits) {
    return (kEuBytes * 8u) / bits;
}

inline uint64_t bits_to_bytes_ceil(uint64_t elem_count, uint32_t bits) {
    return (elem_count * bits + 7ULL) / 8ULL;
}

// Compute maximum per-lane byte end address for an LMEM access.
// Returns false if start_lane >= kNpuNum or per-lane byte end exceeds kLaneSize.
bool check_lmem_tensor_span(uint64_t local_addr,
                            uint32_t n, uint32_t c, uint32_t h, uint32_t w,
                            uint32_t elem_bits,
                            uint64_t n_str, uint64_t c_str, uint64_t h_str, uint64_t w_str,
                            uint32_t& core_peak,
                            std::string& reason) {
    if (n == 0 || c == 0 || h == 0 || w == 0) return true;
    if (local_addr >= kLmemSize) {
        std::ostringstream oss;
        oss << "local_addr=0x" << std::hex << local_addr << std::dec
            << " >= kLmemSize(" << kLmemSize << ")";
        reason = oss.str();
        return false;
    }
    const uint64_t start_lane = local_addr / kLaneSize;
    const uint64_t lane_off = local_addr % kLaneSize;
    if (start_lane >= kNpuNum) {
        reason = "start_lane out of range";
        return false;
    }
    const uint64_t max_c_block = (start_lane + static_cast<uint64_t>(c) - 1ULL) / kNpuNum;
    const uint64_t max_elem_off =
        static_cast<uint64_t>(n - 1u) * n_str +
        max_c_block * c_str +
        static_cast<uint64_t>(h - 1u) * h_str +
        static_cast<uint64_t>(w - 1u) * w_str;
    // End of last element in bytes (for sub-byte Int4, round up to full byte)
    const uint64_t end_byte_off = lane_off + bits_to_bytes_ceil(max_elem_off + 1ULL, elem_bits);
    if (end_byte_off > kLaneSize) {
        std::ostringstream oss;
        oss << "LMEM lane overflow: start_lane=" << start_lane
            << " lane_off=" << lane_off
            << " end_byte=" << end_byte_off
            << " > kLaneSize(" << kLaneSize << ")"
            << " shape=(" << n << "," << c << "," << h << "," << w << ")";
        reason = oss.str();
        return false;
    }
    if (end_byte_off > core_peak) {
        core_peak = static_cast<uint32_t>(end_byte_off);
    }
    return true;
}

void compute_short_strides(ShortStride mode, uint32_t c, uint32_t h, uint32_t w,
                           uint32_t elem_bits, uint64_t local_addr,
                           uint32_t u_n, uint32_t u_c, uint32_t u_h, uint32_t u_w,
                           uint64_t& n_str, uint64_t& c_str, uint64_t& h_str, uint64_t& w_str) {
    const uint64_t start_lane = (local_addr < kLmemSize) ? (local_addr / kLaneSize) : 0ULL;
    const uint64_t c_blocks = div_up(static_cast<uint32_t>(start_lane) + c, kNpuNum);
    if (mode == ShortStride::UserStride) {
        n_str = u_n;
        c_str = u_c;
        h_str = u_h;
        w_str = u_w;
        return;
    }
    if (mode == ShortStride::Compact) {
        w_str = 1;
        h_str = w;
        c_str = static_cast<uint64_t>(h) * w;
        n_str = c_blocks * c_str;
        return;
    }
    // AlignEu (default) / AlignLine
    const uint64_t eu = eu_elems_from_bits(elem_bits);
    const uint64_t hw_aligned = align_up_sz(static_cast<size_t>(h) * w, static_cast<size_t>(eu));
    w_str = 1;
    h_str = w;
    c_str = hw_aligned;
    n_str = c_blocks * hw_aligned;
}

bool is_allowed_msg_id(const CoreTopology& topo, uint16_t msg_id) {
    if (topo.num_cores == 1u) {
        return false; // 1-core must emit ZERO cross-core MsgSync instructions
    }
    if (topo.num_cores == 2u) {
        if (topo.core_start == 0u) return msg_id >= 192u && msg_id <= 215u;
        if (topo.core_start == 1u) return msg_id >= 168u && msg_id <= 187u;
        if (topo.core_start == 2u) return msg_id >= 136u && msg_id <= 155u;
        return false;
    }
    // 4-core: [0x18..0x2F] (24..47)
    return msg_id >= 0x18u && msg_id <= 0x2Fu;
}

} // namespace

bool decode_bdc_stream(const uint8_t* data, size_t size,
                       std::vector<DecodedBdc>& out, std::string* err) {
    out.clear();
    if (data == nullptr || size == 0) {
        if (err) *err = "Empty BDC command stream";
        return false;
    }
    if ((size % kCmdAlignBytes) != 0) {
        if (err) {
            *err = "BDC stream size " + std::to_string(size) +
                   " is not aligned to " + std::to_string(kCmdAlignBytes) + "B";
        }
        return false;
    }

    size_t off = 0;
    uint32_t cmd_id = 0;
    bool saw_end = false;
    while (off < size) {
        if (off + 8u > size) {
            if (err) *err = "Truncated BDC header at offset " + std::to_string(off);
            return false;
        }
        const uint8_t tsk_typ = static_cast<uint8_t>(read_bits(data + off, size - off, 41, 4));
        const uint8_t tsk_eu = static_cast<uint8_t>(read_bits(data + off, size - off, 45, 5));
        BdcKind kind = BdcKind::Unknown;
        const uint32_t sz = bdc_size_for_type(tsk_typ, kind);
        if (sz == 0u || off + sz > size) {
            if (err) {
                std::ostringstream oss;
                oss << "Invalid/truncated BDC descriptor at offset " << off
                    << " (tsk_typ=" << static_cast<int>(tsk_typ)
                    << ", tsk_eu=" << static_cast<int>(tsk_eu) << ")";
                *err = oss.str();
            }
            return false;
        }

        const uint8_t* p = data + off;
        DecodedBdc dec;
        dec.kind = kind;
        dec.byte_offset = static_cast<uint32_t>(off);
        dec.byte_size = sz;
        dec.cmd_id = ++cmd_id;
        dec.tsk_typ = tsk_typ;
        dec.tsk_eu_typ = tsk_eu;
        dec.dep_raw = static_cast<uint32_t>(read_bits(p, sz, 17, 23));
        dec.dep_enable = ((dec.dep_raw & kCmdIdDepEnable) != 0u);
        dec.dep_id = dec.dep_raw & 0xFFFFFu;

        switch (kind) {
            case BdcKind::Mm2: {
                auto& d = dec.mm2;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.opt_opd4_const = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.opt_opd5_const = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.opt_relu = static_cast<uint8_t>(read_bits(p, sz, 4, 1));
                d.opt_rq = static_cast<uint8_t>(read_bits(p, sz, 5, 1));
                d.opt_opd2_prec = static_cast<TiuPrec>(read_bits(p, sz, 6, 3));
                d.opt_opd1_prec = static_cast<TiuPrec>(read_bits(p, sz, 9, 3));
                d.opt_opd2_sign = static_cast<uint8_t>(read_bits(p, sz, 14, 1));
                d.op_code = static_cast<uint8_t>(read_bits(p, sz, 15, 2));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<Mm2EuType>(tsk_eu);
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd1_sign = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 52, 3));
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 55, 1));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 56, 3));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.opt_opd2_const = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 64, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 80, 16));
                d.opd1_c = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.opd1_w = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 128, 3));
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 131, 1));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 132, 1));
                d.opt_res_add = static_cast<uint8_t>(read_bits(p, sz, 133, 1));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 134, 25));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 159, 1));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                break;
            }
            case BdcKind::Ar: {
                auto& d = dec.ar;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 1, 16));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<ArEuType>(tsk_eu);
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_opd2_const = static_cast<uint8_t>(read_bits(p, sz, 52, 1));
                d.tsk_opd_num = static_cast<uint8_t>(read_bits(p, sz, 53, 2));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 55, 1));
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 56, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.opt_opd1_prec = static_cast<TiuPrec>(read_bits(p, sz, 70, 3));
                d.opt_opd2_prec = static_cast<TiuPrec>(read_bits(p, sz, 73, 3));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 76, 1));
                d.opt_opd1_sign = static_cast<uint8_t>(read_bits(p, sz, 77, 1));
                d.short_res0_str = static_cast<ShortStride>(read_bits(p, sz, 78, 3));
                d.short_opd0_str = static_cast<ShortStride>(read_bits(p, sz, 81, 3));
                d.short_opd1_str = static_cast<ShortStride>(read_bits(p, sz, 84, 3));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 87, 3));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.res0_n_str = static_cast<uint32_t>(read_bits(p, sz, 288, 18));
                d.res0_c_str = static_cast<uint32_t>(read_bits(p, sz, 306, 18));
                d.opd0_n_str = static_cast<uint32_t>(read_bits(p, sz, 324, 18));
                d.opd0_c_str = static_cast<uint32_t>(read_bits(p, sz, 342, 18));
                d.opd1_n_str = static_cast<uint32_t>(read_bits(p, sz, 360, 18));
                d.opd1_c_str = static_cast<uint32_t>(read_bits(p, sz, 378, 18));
                d.res0_h_str = static_cast<uint32_t>(read_bits(p, sz, 396, 18));
                d.res0_w_str = static_cast<uint32_t>(read_bits(p, sz, 414, 18));
                d.opd0_h_str = static_cast<uint32_t>(read_bits(p, sz, 432, 18));
                d.opt_opd2_sign = static_cast<uint8_t>(read_bits(p, sz, 450, 1));
                d.opd0_w_str = static_cast<uint32_t>(read_bits(p, sz, 454, 18));
                d.opd1_h_str = static_cast<uint32_t>(read_bits(p, sz, 472, 18));
                d.opd1_w_str = static_cast<uint32_t>(read_bits(p, sz, 490, 18));
                break;
            }
            case BdcKind::RqDq: {
                auto& d = dec.rq_dq;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<RqDqEuType>(tsk_eu);
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 52, 3));
                d.short_opd0_str = static_cast<uint8_t>(read_bits(p, sz, 56, 3));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 67, 6));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 74, 26));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 100, 27));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 127, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 160, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 176, 16));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.res1_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                break;
            }
            case BdcKind::CwBc: {
                auto& d = dec.cw_bc;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 1, 16));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<CwBcEuType>(tsk_eu);
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 50, 3));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 64, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 80, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.opd0_c = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.opd0_w = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                break;
            }
            case BdcKind::Sfu: {
                auto& d = dec.sfu;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<SfuEuType>(tsk_eu);
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.opd2_n_str = static_cast<uint8_t>(read_bits(p, sz, 70, 2));
                d.short_opd1_str = static_cast<uint8_t>(read_bits(p, sz, 72, 3));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 75, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 80, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 96, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 112, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.opd1_n = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.res1_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.opd1_n_str = static_cast<uint16_t>(read_bits(p, sz, 320, 16));
                d.opd1_c_str = static_cast<uint16_t>(read_bits(p, sz, 336, 16));
                d.opd1_h_str = static_cast<uint16_t>(read_bits(p, sz, 352, 16));
                d.opd1_w_str = static_cast<uint16_t>(read_bits(p, sz, 368, 16));
                d.opd3_addr = static_cast<uint32_t>(read_bits(p, sz, 384, 32));
                break;
            }
            case BdcKind::Reduce: {
                auto& d = dec.reduce;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<ReduceEuType>(tsk_eu);
                d.opt_res0_sign = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 60, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 64, 1));
                d.opt_relu = static_cast<uint8_t>(read_bits(p, sz, 65, 1));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 66, 1));
                d.opt_res0_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 70, 3));
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 73, 1));
                d.short_res0_str = static_cast<ShortStride>(read_bits(p, sz, 74, 3));
                d.short_opd0_str = static_cast<ShortStride>(read_bits(p, sz, 77, 3));
                d.tsk_lane_num = read_bits(p, sz, 80, 64);
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 160, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 176, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 192, 16));
                d.opd0_n = static_cast<uint16_t>(read_bits(p, sz, 208, 16));
                d.opd0_c = static_cast<uint16_t>(read_bits(p, sz, 224, 16));
                d.opd0_h = static_cast<uint16_t>(read_bits(p, sz, 240, 16));
                d.opd0_w = static_cast<uint16_t>(read_bits(p, sz, 256, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                break;
            }
            case BdcKind::Cmp: {
                auto& d = dec.cmp;
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.sym_range = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.op_code = static_cast<uint16_t>(read_bits(p, sz, 2, 15));
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<CmpEuType>(tsk_eu);
                d.opt_opd0_const = static_cast<uint8_t>(read_bits(p, sz, 50, 1));
                d.opt_opd1_const = static_cast<uint8_t>(read_bits(p, sz, 51, 1));
                d.opt_opd2_const = static_cast<uint8_t>(read_bits(p, sz, 52, 1));
                d.opt_opd3_const = static_cast<uint8_t>(read_bits(p, sz, 53, 1));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.opt_opd0_prec = static_cast<TiuPrec>(read_bits(p, sz, 64, 3));
                d.opt_opd2_prec = static_cast<TiuPrec>(read_bits(p, sz, 67, 3));
                d.short_opd0_str = static_cast<ShortStride>(read_bits(p, sz, 70, 3));
                d.short_opd1_str = static_cast<ShortStride>(read_bits(p, sz, 73, 3));
                d.opt_opd2_sign = static_cast<uint8_t>(read_bits(p, sz, 126, 1));
                d.opt_opd0_sign = static_cast<uint8_t>(read_bits(p, sz, 127, 1));
                d.res0_n = static_cast<uint16_t>(read_bits(p, sz, 128, 16));
                d.res0_c = static_cast<uint16_t>(read_bits(p, sz, 144, 16));
                d.res0_h = static_cast<uint16_t>(read_bits(p, sz, 160, 16));
                d.res0_w = static_cast<uint16_t>(read_bits(p, sz, 176, 16));
                d.res0_addr = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.res1_addr = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.opd0_addr = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.opd1_addr = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.opd2_addr = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                d.opd3_addr = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.opd1_n_str = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.opd1_c_str = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.opd1_h_str = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                d.opd1_w_str = static_cast<uint16_t>(read_bits(p, sz, 432, 16));
                break;
            }
            case BdcKind::Sys: {
                auto& d = dec.sys;
                d.cmd_id_dep = dec.dep_raw;
                d.dbg_mode = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.tsk_typ = tsk_typ;
                d.tsk_eu_typ = static_cast<SysEuType>(tsk_eu);
                d.reg_vld = static_cast<uint8_t>(read_bits(p, sz, 50, 2));
                d.reg_idx = static_cast<uint8_t>(read_bits(p, sz, 52, 7));
                d.pwr_step = static_cast<uint8_t>(read_bits(p, sz, 59, 4));
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 63, 1));
                d.imm = read_bits(p, sz, 64, 64);
                break;
            }
            default:
                return false;
        }

        out.push_back(dec);
        off += sz;
        if (kind == BdcKind::Sys && dec.sys.tsk_eu_typ == SysEuType::End) {
            saw_end = true;
            // Verify remaining alignment padding is all zero and < kCmdAlignBytes
            if (size - off >= kCmdAlignBytes) {
                if (err) *err = "Excess bytes after TiuSys::End (" + std::to_string(size - off) + "B)";
                return false;
            }
            for (size_t k = off; k < size; ++k) {
                if (data[k] != 0) {
                    if (err) *err = "Non-zero padding byte after TiuSys::End at offset " + std::to_string(k);
                    return false;
                }
            }
            break;
        }
    }
    if (!saw_end) {
        if (err) *err = "BDC stream missing TiuSys::End terminator";
        return false;
    }
    return true;
}

bool decode_gdma_stream(const uint8_t* data, size_t size,
                        std::vector<DecodedGdma>& out, std::string* err) {
    out.clear();
    if (data == nullptr || size == 0) {
        if (err) *err = "Empty GDMA command stream";
        return false;
    }
    if ((size % kCmdAlignBytes) != 0) {
        if (err) {
            *err = "GDMA stream size " + std::to_string(size) +
                   " is not aligned to " + std::to_string(kCmdAlignBytes) + "B";
        }
        return false;
    }

    size_t off = 0;
    uint32_t cmd_id = 0;
    bool saw_end = false;
    while (off < size) {
        if (off + 16u > size) {
            if (err) *err = "Truncated GDMA header at offset " + std::to_string(off);
            return false;
        }
        const uint8_t cmd_type = static_cast<uint8_t>(read_bits(data + off, size - off, 32, 5));
        const uint8_t sp_func = static_cast<uint8_t>(read_bits(data + off, size - off, 37, 3));
        GdmaKind kind = GdmaKind::Unknown;
        const uint32_t sz = gdma_size_for_type(cmd_type, kind);
        if (sz == 0u || off + sz > size) {
            if (err) {
                std::ostringstream oss;
                oss << "Invalid/truncated GDMA descriptor at offset " << off
                    << " (cmd_type=" << static_cast<int>(cmd_type)
                    << ", sp_func=" << static_cast<int>(sp_func) << ")";
                *err = oss.str();
            }
            return false;
        }

        const uint8_t* p = data + off;
        DecodedGdma dec;
        dec.kind = kind;
        dec.byte_offset = static_cast<uint32_t>(off);
        dec.byte_size = sz;
        dec.cmd_id = ++cmd_id;
        dec.cmd_type = cmd_type;
        dec.sp_func = sp_func;
        dec.dep_raw = static_cast<uint32_t>(read_bits(p, sz, 64, 21));
        dec.dep_enable = ((dec.dep_raw & kCmdIdDepEnable) != 0u);
        dec.dep_id = dec.dep_raw & 0xFFFFFu;

        switch (kind) {
            case GdmaKind::Tensor: {
                auto& d = dec.tensor;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = static_cast<DmaSpFunc>(sp_func);
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_nstride = static_cast<uint32_t>(read_bits(p, sz, 128, 32));
                d.src_cstride = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.src_hstride = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.src_wstride = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.dst_nstride = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.dst_cstride = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.dst_hstride = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                d.dst_wstride = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.src_nsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.src_csize = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.src_hsize = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                d.src_wsize = static_cast<uint16_t>(read_bits(p, sz, 432, 16));
                d.dst_nsize = static_cast<uint16_t>(read_bits(p, sz, 448, 16));
                d.dst_csize = static_cast<uint16_t>(read_bits(p, sz, 464, 16));
                d.dst_hsize = static_cast<uint16_t>(read_bits(p, sz, 480, 16));
                d.dst_wsize = static_cast<uint16_t>(read_bits(p, sz, 496, 16));
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.reduce_enable = static_cast<uint8_t>(read_bits(p, sz, 640, 1));
                d.reduce_opcode = static_cast<uint8_t>(read_bits(p, sz, 641, 3));
                d.reduce_op_sum = static_cast<uint8_t>(read_bits(p, sz, 644, 1));
                d.scale_const_val = static_cast<uint16_t>(read_bits(p, sz, 656, 16));
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case GdmaKind::Matrix: {
                auto& d = dec.matrix;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = sp_func;
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_nstride = static_cast<uint32_t>(read_bits(p, sz, 128, 32));
                d.src_cstride = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.src_hstride = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                d.src_wstride = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.dst_nstride = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.dst_cstride = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                d.dst_hstride = static_cast<uint32_t>(read_bits(p, sz, 320, 32));
                d.dst_wstride = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.src_nsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.src_csize = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.src_hsize = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                d.src_wsize = static_cast<uint16_t>(read_bits(p, sz, 432, 16));
                d.dst_nsize = static_cast<uint16_t>(read_bits(p, sz, 448, 16));
                d.dst_csize = static_cast<uint16_t>(read_bits(p, sz, 464, 16));
                d.dst_hsize = static_cast<uint16_t>(read_bits(p, sz, 480, 16));
                d.dst_wsize = static_cast<uint16_t>(read_bits(p, sz, 496, 16));
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case GdmaKind::General: {
                auto& d = dec.general;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = sp_func;
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_nsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                d.src_csize = static_cast<uint16_t>(read_bits(p, sz, 400, 16));
                d.src_hsize = static_cast<uint16_t>(read_bits(p, sz, 416, 16));
                const uint32_t w_lo = static_cast<uint32_t>(read_bits(p, sz, 432, 16));
                const uint32_t w_hi = static_cast<uint32_t>(read_bits(p, sz, 496, 16));
                d.src_wsize = (w_hi << 16) | w_lo;
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case GdmaKind::Gather: {
                auto& d = dec.gather;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = sp_func;
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                d.src_cstride = static_cast<uint32_t>(read_bits(p, sz, 128, 32));
                const uint32_t src_hs_word = static_cast<uint32_t>(read_bits(p, sz, 160, 32));
                d.src_hstride = static_cast<uint16_t>(src_hs_word & 0xFFFFu);
                d.dst_cstride = static_cast<uint32_t>(read_bits(p, sz, 192, 32));
                const uint32_t dst_hs_word = static_cast<uint32_t>(read_bits(p, sz, 224, 32));
                d.dst_hstride = static_cast<uint16_t>(dst_hs_word & 0xFFFFu);
                d.index_cstride = static_cast<uint32_t>(read_bits(p, sz, 256, 32));
                d.start_point = static_cast<uint32_t>(read_bits(p, sz, 288, 32));
                const uint32_t idx_c_hi = static_cast<uint32_t>(read_bits(p, sz, 320, 16));
                const uint32_t src_c_lo = static_cast<uint32_t>(read_bits(p, sz, 336, 16));
                d.src_csize = (src_hs_word & 0xFFFF0000u) | src_c_lo;
                d.src_hsize = static_cast<uint32_t>(read_bits(p, sz, 352, 32));
                d.src_wsize = static_cast<uint16_t>(read_bits(p, sz, 384, 16));
                const uint32_t dst_c_lo = static_cast<uint32_t>(read_bits(p, sz, 400, 16));
                d.dst_csize = (dst_hs_word & 0xFFFF0000u) | dst_c_lo;
                d.dst_hsize = static_cast<uint32_t>(read_bits(p, sz, 416, 32));
                d.dst_wsize = static_cast<uint16_t>(read_bits(p, sz, 448, 16));
                const uint32_t idx_c_lo = static_cast<uint32_t>(read_bits(p, sz, 464, 16));
                d.index_csize = (idx_c_hi << 16) | idx_c_lo;
                d.index_hsize = static_cast<uint32_t>(read_bits(p, sz, 480, 32));
                d.src_addr = read_bits(p, sz, 512, 45);
                d.dst_addr = read_bits(p, sz, 576, 45);
                d.index_addr = read_bits(p, sz, 640, 45);
                d.default_lanemask1 = static_cast<uint32_t>(read_bits(p, sz, 704, 32));
                d.default_lanemask2 = static_cast<uint32_t>(read_bits(p, sz, 736, 32));
                break;
            }
            case GdmaKind::Sys: {
                auto& d = dec.sys;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_short = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = static_cast<DmaSysSpFunc>(sp_func);
                d.fill_constant_en = static_cast<uint8_t>(read_bits(p, sz, 40, 1));
                d.src_data_format = static_cast<uint8_t>(read_bits(p, sz, 41, 4));
                d.cmd_id_dep = dec.dep_raw;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 87, 1));
                d.constant_value = static_cast<uint32_t>(read_bits(p, sz, 96, 32));
                break;
            }
            default:
                return false;
        }

        out.push_back(dec);
        off += sz;
        if (kind == GdmaKind::Sys && dec.sys.sp_func == DmaSysSpFunc::ChainEnd) {
            saw_end = true;
            if (size - off >= kCmdAlignBytes) {
                if (err) *err = "Excess bytes after DmaSys::ChainEnd (" + std::to_string(size - off) + "B)";
                return false;
            }
            for (size_t k = off; k < size; ++k) {
                if (data[k] != 0) {
                    if (err) *err = "Non-zero padding byte after DmaSys::ChainEnd at offset " + std::to_string(k);
                    return false;
                }
            }
            break;
        }
    }
    if (!saw_end) {
        if (err) *err = "GDMA stream missing DmaSys::ChainEnd terminator";
        return false;
    }
    return true;
}

bool decode_cdma_stream(const uint8_t* data, size_t size,
                        std::vector<DecodedCdma>& out, std::string* err) {
    out.clear();
    if (data == nullptr || size == 0) {
        if (err) *err = "Empty CDMA command stream";
        return false;
    }
    if ((size % kCmdAlignBytes) != 0) {
        if (err) {
            *err = "CDMA stream size " + std::to_string(size) +
                   " is not aligned to " + std::to_string(kCmdAlignBytes) + "B";
        }
        return false;
    }

    size_t off = 0;
    uint32_t cmd_id = 0;
    bool saw_end = false;
    while (off < size) {
        if (off + 16u > size) {
            if (err) *err = "Truncated CDMA header at offset " + std::to_string(off);
            return false;
        }
        const uint8_t cmd_type = static_cast<uint8_t>(read_bits(data + off, size - off, 4, 4));
        const uint8_t sp_func = static_cast<uint8_t>(read_bits(data + off, size - off, 8, 4));
        CdmaKind kind = CdmaKind::Unknown;
        const uint32_t sz = cdma_size_for_type(cmd_type, kind);
        if (sz == 0u || off + sz > size) {
            if (err) {
                std::ostringstream oss;
                oss << "Invalid/truncated CDMA descriptor at offset " << off
                    << " (cmd_type=" << static_cast<int>(cmd_type)
                    << ", sp_func=" << static_cast<int>(sp_func) << ")";
                *err = oss.str();
            }
            return false;
        }

        const uint8_t* p = data + off;
        DecodedCdma dec;
        dec.kind = kind;
        dec.byte_offset = static_cast<uint32_t>(off);
        dec.byte_size = sz;
        dec.cmd_id = ++cmd_id;
        dec.cmd_type = cmd_type;
        dec.sp_func = sp_func;

        switch (kind) {
            case CdmaKind::Send: {
                auto& d = dec.send;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_type = cmd_type;
                d.src_data_format = static_cast<DmaFormat>(read_bits(p, sz, 12, 4));
                const uint64_t hi = read_bits(p, sz, 16, 13);
                d.psum_op = static_cast<uint8_t>(read_bits(p, sz, 29, 3));
                d.n_elems = static_cast<uint32_t>(read_bits(p, sz, 32, 32));
                const uint64_t lo = read_bits(p, sz, 224, 32);
                d.src_addr = (hi << 32) | lo;
                break;
            }
            case CdmaKind::Recv: {
                auto& d = dec.recv;
                d.intr_en = static_cast<uint8_t>(read_bits(p, sz, 0, 1));
                d.stride_enable = static_cast<uint8_t>(read_bits(p, sz, 1, 1));
                d.nchw_copy = static_cast<uint8_t>(read_bits(p, sz, 2, 1));
                d.cmd_type = cmd_type;
                d.dst_data_format = static_cast<DmaFormat>(read_bits(p, sz, 11, 4));
                const uint64_t hi = read_bits(p, sz, 16, 13);
                d.reduce_op = static_cast<CdmaReduceOp>(read_bits(p, sz, 29, 3));
                d.n_elems = static_cast<uint32_t>(read_bits(p, sz, 32, 32));
                const uint64_t lo = read_bits(p, sz, 224, 32);
                d.dst_addr = (hi << 32) | lo;
                break;
            }
            case CdmaKind::Sys: {
                auto& d = dec.sys;
                d.break_point = static_cast<uint8_t>(read_bits(p, sz, 3, 1));
                d.cmd_type = cmd_type;
                d.sp_func = static_cast<CdmaSysSpFunc>(sp_func);
                d.msg_id = static_cast<uint8_t>(read_bits(p, sz, 32, 8));
                d.msg_cnt = static_cast<uint8_t>(read_bits(p, sz, 40, 4));
                break;
            }
            default:
                return false;
        }

        out.push_back(dec);
        off += sz;
        if (kind == CdmaKind::Sys && dec.sys.sp_func == CdmaSysSpFunc::ChainEnd && dec.sys.break_point == 1u) {
            saw_end = true;
            if (size - off >= kCmdAlignBytes) {
                if (err) *err = "Excess bytes after CdmaSys::ChainEnd (" + std::to_string(size - off) + "B)";
                return false;
            }
            for (size_t k = off; k < size; ++k) {
                if (data[k] != 0) {
                    if (err) *err = "Non-zero padding byte after CdmaSys::ChainEnd at offset " + std::to_string(k);
                    return false;
                }
            }
            break;
        }
    }
    if (!saw_end) {
        if (err) *err = "CDMA stream missing CdmaSys::ChainEnd terminator";
        return false;
    }
    return true;
}

std::string VerifyReport::summary() const {
    std::ostringstream oss;
    oss << (ok ? "PASS" : "FAIL")
        << " cores=" << num_cores << "@" << core_start
        << " bdc=" << total_bdc_cmds
        << " gdma=" << total_gdma_cmds
        << " msgsync=" << total_msg_sync_ops
        << " patches=" << total_patch_slots
        << " peak_lmem=" << peak_lmem_bytes_per_lane << "B/" << kLaneSize << "B";
    if (!errors.empty()) {
        oss << " errors(" << errors.size() << ")=" << errors[0];
    }
    return oss.str();
}

VerifyReport verify_cmd_buffer(const MultiCoreCmdBuffer& cmd_buf,
                               const std::vector<TensorBinding>& bindings,
                               const VerifyOptions& opts) {
    VerifyReport rep;
    const CoreTopology topo = cmd_buf.topology();
    rep.num_cores = topo.num_cores;
    rep.core_start = topo.core_start;
    if (!topo.valid()) {
        rep.errors.push_back("Invalid CoreTopology: " + topo.to_string());
        return rep;
    }

    auto add_err = [&](const std::string& msg) {
        if (rep.errors.size() < 64u) {
            rep.errors.push_back(msg);
        }
    };

    // Gate 1: TPU coprocessor 256B Tag base alignment on TensorBindings
    std::unordered_map<uint8_t, TensorBinding> binding_by_tag;
    if (opts.check_alignment) {
        for (size_t i = 0; i < bindings.size(); ++i) {
            const auto& b = bindings[i];
            if ((b.user_addr & 255ULL) != 0ULL) {
                std::ostringstream oss;
                oss << "Gate1[Align]: TensorBinding[" << i << "] user_addr=0x"
                    << std::hex << b.user_addr << std::dec
                    << " is not 256-byte aligned (mod 256 = " << (b.user_addr & 255ULL) << ")";
                add_err(oss.str());
            }
            const uint8_t tag = extract_tag(b.compiled_addr);
            const uint64_t comp_off = extract_offset(b.compiled_addr);
            if (tag < kTagCoeff || tag > kTagUserEnd) {
                add_err("Gate1[Align]: TensorBinding[" + std::to_string(i) +
                        "] has invalid DDR tag=" + std::to_string(tag));
            }
            if ((comp_off & 255ULL) != 0ULL) {
                std::ostringstream oss;
                oss << "Gate1[Align]: TensorBinding[" << i << "] compiled_addr offset=0x"
                    << std::hex << comp_off << std::dec << " is not 256-byte aligned";
                add_err(oss.str());
            }
            binding_by_tag[tag] = b;
        }
    }

    // Decode all active cores' BDC and GDMA streams
    std::array<std::vector<DecodedBdc>, kCoreNum> bdc_streams;
    std::array<std::vector<DecodedGdma>, kCoreNum> gdma_streams;
    std::array<std::unordered_map<uint32_t, const DecodedGdma*>, kCoreNum> gdma_by_offset;
    std::vector<DecodedCdma> cdma_stream;
    const bool has_cdma = cmd_buf.has_cdma();

    for (uint32_t c = 0; c < topo.num_cores; ++c) {
        const auto& st = cmd_buf.core(c);
        std::string derr;
        if (!decode_bdc_stream(st.bdc_data(), st.bdc_size(), bdc_streams[c], &derr)) {
            add_err("Core " + std::to_string(c) + " BDC decode: " + derr);
            continue;
        }
        if (bdc_streams[c].size() != st.bdc_cmd_count()) {
            add_err("Core " + std::to_string(c) + " BDC count mismatch: decoded=" +
                    std::to_string(bdc_streams[c].size()) + " recorded=" +
                    std::to_string(st.bdc_cmd_count()));
        }
        if (!decode_gdma_stream(st.gdma_data(), st.gdma_size(), gdma_streams[c], &derr)) {
            add_err("Core " + std::to_string(c) + " GDMA decode: " + derr);
            continue;
        }
        if (gdma_streams[c].size() != st.gdma_cmd_count()) {
            add_err("Core " + std::to_string(c) + " GDMA count mismatch: decoded=" +
                    std::to_string(gdma_streams[c].size()) + " recorded=" +
                    std::to_string(st.gdma_cmd_count()));
        }
        rep.total_bdc_cmds += static_cast<uint32_t>(bdc_streams[c].size());
        rep.total_gdma_cmds += static_cast<uint32_t>(gdma_streams[c].size());
        for (const auto& g : gdma_streams[c]) {
            gdma_by_offset[c][g.byte_offset] = &g;
        }
    }

    if (has_cdma) {
        std::string derr;
        if (!decode_cdma_stream(cmd_buf.cdma().data(), cmd_buf.cdma().size(), cdma_stream, &derr)) {
            add_err("CDMA decode: " + derr);
        } else if (cdma_stream.size() != cmd_buf.cdma().cmd_count()) {
            add_err("CDMA count mismatch: decoded=" + std::to_string(cdma_stream.size()) +
                    " recorded=" + std::to_string(cmd_buf.cdma().cmd_count()));
        } else {
            rep.total_cdma_cmds = static_cast<uint32_t>(cdma_stream.size());
        }
    }

    if (!rep.errors.empty()) {
        rep.ok = false;
        return rep;
    }

    // Gate 2: LMEM 256 KiB / Lane Capacity & Bounds Audit
    if (opts.check_lmem_bounds) {
        for (uint32_t c = 0; c < topo.num_cores; ++c) {
            uint32_t& peak = rep.core_peak_lmem[c];

            for (const auto& b : bdc_streams[c]) {
                auto check_span = [&](const char* label, uint64_t addr,
                                      uint32_t n, uint32_t ch, uint32_t h, uint32_t w,
                                      uint32_t bits,
                                      uint64_t ns, uint64_t cs, uint64_t hs, uint64_t ws) {
                    std::string why;
                    if (!check_lmem_tensor_span(addr, n, ch, h, w, bits, ns, cs, hs, ws, peak, why)) {
                        add_err("Gate2[LMEM] Core" + std::to_string(c) + " BDC#" +
                                std::to_string(b.cmd_id) + " " + label + ": " + why);
                    }
                };
                auto check_eu = [&](const char* label, uint64_t addr,
                                    uint32_t n, uint32_t ch, uint32_t h, uint32_t w,
                                    uint32_t bits, ShortStride mode = ShortStride::AlignEu,
                                    uint32_t un = 0, uint32_t uc = 0, uint32_t uh = 0, uint32_t uw = 0) {
                    uint64_t ns = 0, cs = 0, hs = 0, ws = 1;
                    compute_short_strides(mode, ch, h, w, bits, addr, un, uc, uh, uw, ns, cs, hs, ws);
                    check_span(label, addr, n, ch, h, w, bits, ns, cs, hs, ws);
                };

                switch (b.kind) {
                    case BdcKind::Mm2: {
                        const auto& d = b.mm2;
                        uint32_t opd0_c = d.res0_c;
                        uint32_t opd0_w = (d.tsk_eu_typ == Mm2EuType::NN) ? d.opd1_c : d.opd1_w;
                        if (d.tsk_eu_typ == Mm2EuType::TT) {
                            opd0_c = d.opd1_w;
                            opd0_w = d.res0_c;
                        }
                        if (!d.opt_opd0_const) {
                            check_eu("Mm2.opd0", d.opd0_addr, 1, opd0_c, 1, opd0_w, tiu_prec_bits(d.opt_opd0_prec));
                        }
                        if (!d.opt_opd1_const) {
                            check_eu("Mm2.opd1", d.opd1_addr, 1, d.opd1_c, 1, d.opd1_w, tiu_prec_bits(d.opt_opd1_prec));
                        }
                        if (!d.opt_opd2_const) {
                            check_eu("Mm2.opd2", d.opd2_addr, 1, 1, 1, d.res0_w, tiu_prec_bits(d.opt_opd2_prec));
                        }
                        check_eu("Mm2.res0", d.res0_addr, 1, d.res0_c, 1, d.res0_w, tiu_prec_bits(d.opt_res0_prec));
                        break;
                    }
                    case BdcKind::Ar: {
                        const auto& d = b.ar;
                        check_eu("Ar.res0", d.res0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                 tiu_prec_bits(d.opt_res0_prec), d.short_res0_str,
                                 d.res0_n_str, d.res0_c_str, d.res0_h_str, d.res0_w_str);
                        if (!d.opt_opd0_const) {
                            check_eu("Ar.opd0", d.opd0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                     tiu_prec_bits(d.opt_opd0_prec), d.short_opd0_str,
                                     d.opd0_n_str, d.opd0_c_str, d.opd0_h_str, d.opd0_w_str);
                        }
                        if (d.tsk_opd_num >= 2 && !d.opt_opd1_const) {
                            check_eu("Ar.opd1", d.opd1_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                     tiu_prec_bits(d.opt_opd1_prec), d.short_opd1_str,
                                     d.opd1_n_str, d.opd1_c_str, d.opd1_h_str, d.opd1_w_str);
                        }
                        if (d.tsk_opd_num >= 3 && !d.opt_opd2_const) {
                            check_eu("Ar.opd2", d.opd2_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                     tiu_prec_bits(d.opt_opd2_prec), ShortStride::AlignEu);
                        }
                        break;
                    }
                    case BdcKind::RqDq: {
                        const auto& d = b.rq_dq;
                        check_eu("Dq2.opd0", d.opd0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                 tiu_prec_bits(d.opt_opd0_prec), ShortStride::AlignEu);
                        check_eu("Dq2.res0", d.res0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                 tiu_prec_bits(d.opt_res0_prec), ShortStride::AlignEu);
                        if (!d.opt_opd1_const && d.tsk_eu_typ == RqDqEuType::Dq2) {
                            const uint32_t gsize = 32u << d.opd2_n_str;
                            const uint32_t ng = std::max<uint32_t>(1u, d.res0_w / gsize);
                            check_eu("Dq2.scale_zp", d.opd1_addr, d.res0_n, d.res0_c, d.res0_h, ng,
                                     32u, ShortStride::Compact);
                        }
                        break;
                    }
                    case BdcKind::CwBc: {
                        const auto& d = b.cw_bc;
                        const uint32_t bits = tiu_prec_bits(d.opt_res0_prec);
                        check_eu("CwBc.opd0", d.opd0_addr, d.res0_n, d.opd0_c, d.res0_h, d.opd0_w, bits);
                        check_eu("CwBc.res0", d.res0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w, bits);
                        break;
                    }
                    case BdcKind::Sfu: {
                        const auto& d = b.sfu;
                        check_eu("Sfu.opd0", d.opd0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                 tiu_prec_bits(d.opt_opd0_prec));
                        check_eu("Sfu.res0", d.res0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                 tiu_prec_bits(d.opt_res0_prec));
                        break;
                    }
                    case BdcKind::Reduce: {
                        const auto& d = b.reduce;
                        check_eu("Reduce.opd0", d.opd0_addr, d.opd0_n, d.opd0_c, d.opd0_h, d.opd0_w,
                                 tiu_prec_bits(d.opt_opd0_prec), d.short_opd0_str);
                        check_eu("Reduce.res0", d.res0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                 tiu_prec_bits(d.opt_res0_prec), d.short_res0_str);
                        break;
                    }
                    case BdcKind::Cmp: {
                        const auto& d = b.cmp;
                        if (!d.opt_opd0_const) {
                            check_eu("Cmp.opd0", d.opd0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                     tiu_prec_bits(d.opt_opd0_prec), d.short_opd0_str);
                        }
                        if (!d.opt_opd1_const) {
                            check_eu("Cmp.opd1", d.opd1_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                     tiu_prec_bits(d.opt_opd0_prec), d.short_opd1_str,
                                     d.opd1_n_str, d.opd1_c_str, d.opd1_h_str, d.opd1_w_str);
                        }
                        if (!d.opt_opd2_const) {
                            check_eu("Cmp.opd2", d.opd2_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                     tiu_prec_bits(d.opt_opd2_prec), ShortStride::AlignEu);
                        }
                        if (!d.opt_opd3_const) {
                            check_eu("Cmp.opd3", d.opd3_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                     tiu_prec_bits(d.opt_opd2_prec), ShortStride::AlignEu);
                        }
                        check_eu("Cmp.res0", d.res0_addr, d.res0_n, d.res0_c, d.res0_h, d.res0_w,
                                 tiu_prec_bits(d.opt_opd2_prec), ShortStride::AlignEu);
                        break;
                    }
                    case BdcKind::Sys:
                    case BdcKind::Unknown:
                        break;
                }
            }

            for (const auto& g : gdma_streams[c]) {
                auto check_dma_ddr_tag = [&](const char* label, uint64_t addr45) {
                    const uint8_t tag = extract_tag(addr45);
                    if (tag == kTagLocalMem || tag == kTagL2Sram) return;
                    if (opts.strict_bindings && !bindings.empty() && binding_by_tag.find(tag) == binding_by_tag.end()) {
                        add_err("Gate1[Binding] Core" + std::to_string(c) + " GDMA#" +
                                std::to_string(g.cmd_id) + " " + label + " references unbound tag=" +
                                std::to_string(tag));
                    }
                };
                if (g.kind == GdmaKind::Tensor) {
                    const auto& d = g.tensor;
                    const uint32_t bits = dma_format_bits(d.src_data_format);
                    if (!d.fill_constant_en) {
                        if (extract_tag(d.src_addr) == kTagLocalMem) {
                            std::string why;
                            if (!check_lmem_tensor_span(extract_offset(d.src_addr),
                                                        d.src_nsize, d.src_csize, d.src_hsize, d.src_wsize,
                                                        bits, d.src_nstride, d.src_cstride, d.src_hstride, d.src_wstride,
                                                        peak, why)) {
                                add_err("Gate2[LMEM] Core" + std::to_string(c) + " GDMA#" +
                                        std::to_string(g.cmd_id) + " Tensor.src: " + why);
                            }
                        } else {
                            check_dma_ddr_tag("Tensor.src", d.src_addr);
                        }
                    }
                    if (extract_tag(d.dst_addr) == kTagLocalMem) {
                        std::string why;
                        if (!check_lmem_tensor_span(extract_offset(d.dst_addr),
                                                    d.dst_nsize, d.dst_csize, d.dst_hsize, d.dst_wsize,
                                                    bits, d.dst_nstride, d.dst_cstride, d.dst_hstride, d.dst_wstride,
                                                    peak, why)) {
                            add_err("Gate2[LMEM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " Tensor.dst: " + why);
                        }
                    } else {
                        check_dma_ddr_tag("Tensor.dst", d.dst_addr);
                    }
                } else if (g.kind == GdmaKind::Matrix) {
                    const auto& d = g.matrix;
                    const uint32_t bits = dma_format_bits(d.src_data_format);
                    if (!d.fill_constant_en && extract_tag(d.src_addr) == kTagLocalMem) {
                        std::string why;
                        if (!check_lmem_tensor_span(extract_offset(d.src_addr),
                                                    d.src_nsize, d.src_csize, d.src_hsize, d.src_wsize,
                                                    bits, d.src_nstride, d.src_cstride, d.src_hstride, d.src_wstride,
                                                    peak, why)) {
                            add_err("Gate2[LMEM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " Matrix.src: " + why);
                        }
                    }
                    if (extract_tag(d.dst_addr) == kTagLocalMem) {
                        std::string why;
                        if (!check_lmem_tensor_span(extract_offset(d.dst_addr),
                                                    d.dst_nsize, d.dst_csize, d.dst_hsize, d.dst_wsize,
                                                    bits, d.dst_nstride, d.dst_cstride, d.dst_hstride, d.dst_wstride,
                                                    peak, why)) {
                            add_err("Gate2[LMEM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " Matrix.dst: " + why);
                        }
                    }
                } else if (g.kind == GdmaKind::General) {
                    const auto& d = g.general;
                    const uint64_t n_bytes = bits_to_bytes_ceil(
                        static_cast<uint64_t>(d.src_nsize) * d.src_csize * d.src_hsize * d.src_wsize,
                        dma_format_bits(d.src_data_format));
                    if (extract_tag(d.src_addr) == 0u) {
                        if (!is_l2_sram_span_valid(d.src_addr, n_bytes)) {
                            add_err("Gate2[L2SRAM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " General.src outside 1 MiB L2 SRAM");
                        }
                    } else {
                        check_dma_ddr_tag("General.src", d.src_addr);
                    }
                    if (extract_tag(d.dst_addr) == 0u) {
                        if (!is_l2_sram_span_valid(d.dst_addr, n_bytes)) {
                            add_err("Gate2[L2SRAM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " General.dst outside 1 MiB L2 SRAM");
                        }
                    } else {
                        check_dma_ddr_tag("General.dst", d.dst_addr);
                    }
                } else if (g.kind == GdmaKind::Gather) {
                    const auto& d = g.gather;
                    const uint32_t bits = dma_format_bits(d.src_data_format);
                    if (extract_tag(d.src_addr) == kTagLocalMem) {
                        std::string why;
                        if (!check_lmem_tensor_span(extract_offset(d.src_addr),
                                                    1u, d.src_csize, d.src_hsize, d.src_wsize,
                                                    bits, 0u, d.src_cstride, d.src_hstride, 1u,
                                                    peak, why)) {
                            add_err("Gate2[LMEM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " Gather.src: " + why);
                        }
                    } else {
                        check_dma_ddr_tag("Gather.src", d.src_addr);
                    }
                    if (extract_tag(d.dst_addr) == kTagLocalMem) {
                        std::string why;
                        if (!check_lmem_tensor_span(extract_offset(d.dst_addr),
                                                    1u, d.dst_csize, d.dst_hsize, d.dst_wsize,
                                                    bits, 0u, d.dst_cstride, d.dst_hstride, 1u,
                                                    peak, why)) {
                            add_err("Gate2[LMEM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " Gather.dst: " + why);
                        }
                    } else {
                        check_dma_ddr_tag("Gather.dst", d.dst_addr);
                    }
                    if (extract_tag(d.index_addr) == kTagLocalMem) {
                        std::string why;
                        if (!check_lmem_tensor_span(extract_offset(d.index_addr),
                                                    1u, d.index_csize, d.index_hsize, 1u,
                                                    32u, 0u, d.index_cstride, 1u, 1u,
                                                    peak, why)) {
                            add_err("Gate2[LMEM] Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " Gather.index: " + why);
                        }
                    } else {
                        check_dma_ddr_tag("Gather.index", d.index_addr);
                    }
                }
            }

            if (peak > rep.peak_lmem_bytes_per_lane) {
                rep.peak_lmem_bytes_per_lane = peak;
            }
        }
        if (has_cdma) {
            for (const auto& cd : cdma_stream) {
                if (cd.kind == CdmaKind::Send) {
                    const uint8_t tag = extract_tag(cd.send.src_addr);
                    if (tag < kTagCoeff || tag > kTagUserEnd) {
                        add_err("Gate2[CDMA] CDMA#" + std::to_string(cd.cmd_id) +
                                " Send has invalid DDR tag=" + std::to_string(tag));
                    } else if (opts.strict_bindings && !bindings.empty() &&
                               binding_by_tag.find(tag) == binding_by_tag.end()) {
                        add_err("Gate1[Binding] CDMA#" + std::to_string(cd.cmd_id) +
                                " Send references unbound tag=" + std::to_string(tag));
                    }
                } else if (cd.kind == CdmaKind::Recv) {
                    const uint64_t n_bytes = bits_to_bytes_ceil(
                        cd.recv.n_elems, dma_format_bits(cd.recv.dst_data_format));
                    if (extract_tag(cd.recv.dst_addr) == 0u) {
                        if (!is_l2_sram_span_valid(cd.recv.dst_addr, n_bytes)) {
                            add_err("Gate2[L2SRAM] CDMA#" + std::to_string(cd.cmd_id) +
                                    " Recv dst outside 1 MiB L2 SRAM");
                        }
                    }
                }
            }
        }
    }

    // Gate 3: 1/2/4-Core (+ optional CDMA) MsgSync Slot Isolation, Count Balance & Deadlock Freedom
    if (opts.check_msg_sync || opts.check_dep_deadlock) {
        const uint8_t expected_engines = topo.total_engines();
        std::array<uint32_t, 512> send_counts{};
        std::array<uint32_t, 512> wait_counts{};
        std::array<uint8_t, 512> msg_cnt_seen{};

        auto check_msg_cnt = [&](const std::string& who, uint16_t mid, uint8_t cnt, bool allow_c2c) {
            if (!is_allowed_msg_id(topo, mid)) {
                add_err("Gate3[MsgSync] " + who + " illegal msg_id=" + std::to_string(mid) +
                        " for topology " + topo.to_string());
                return;
            }
            bool valid_cnt = (cnt == expected_engines);
            if (!valid_cnt && allow_c2c && has_cdma && topo.num_cores == kCoreNum && topo.core_start == 0u) {
                if (mid >= kC2cGdmaBarrierBase && mid < kC2cCdmaSyncBase && cnt == kCoreNum) {
                    valid_cnt = true;
                } else if (mid >= kC2cCdmaSyncBase && mid <= 0x2Fu && cnt == 2u) {
                    valid_cnt = true;
                }
            }
            if (!valid_cnt) {
                add_err("Gate3[MsgSync] " + who + " cnt=" + std::to_string(cnt) +
                        " invalid for msg_id=" + std::to_string(mid));
            }
            if (msg_cnt_seen[mid] != 0u && msg_cnt_seen[mid] != cnt) {
                add_err("Gate3[MsgSync] " + who + " mixed cnt values on msg_id=" + std::to_string(mid));
            }
            msg_cnt_seen[mid] = cnt;
        };

        for (uint32_t c = 0; c < topo.num_cores; ++c) {
            if (opts.check_dep_deadlock) {
                if (bdc_streams[c].size() > kMaxHardwareCmdId) {
                    add_err("Gate3[CmdId] Core" + std::to_string(c) + " bdc_cmd_count=" +
                            std::to_string(bdc_streams[c].size()) +
                            " exceeds 20-bit hardware limit " + std::to_string(kMaxHardwareCmdId));
                }
                if (gdma_streams[c].size() > kMaxHardwareCmdId) {
                    add_err("Gate3[CmdId] Core" + std::to_string(c) + " gdma_cmd_count=" +
                            std::to_string(gdma_streams[c].size()) +
                            " exceeds 20-bit hardware limit " + std::to_string(kMaxHardwareCmdId));
                }
            }
            for (const auto& b : bdc_streams[c]) {
                if (opts.check_dep_deadlock) {
                    const uint32_t dep_chk = (b.kind == BdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                    if (dep_chk > gdma_streams[c].size()) {
                        add_err("Gate3[Dep] Core" + std::to_string(c) + " BDC#" +
                                std::to_string(b.cmd_id) + " dep_gdma=" + std::to_string(dep_chk) +
                                " exceeds gdma_count=" + std::to_string(gdma_streams[c].size()));
                    }
                }
                if (opts.check_msg_sync && b.kind == BdcKind::Sys &&
                    (b.sys.tsk_eu_typ == SysEuType::SendMsg || b.sys.tsk_eu_typ == SysEuType::WaitMsg)) {
                    const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                    const uint8_t cnt = static_cast<uint8_t>((b.sys.imm >> 16) & 0x7Fu);
                    rep.total_msg_sync_ops++;
                    check_msg_cnt("Core" + std::to_string(c) + " BDC#" + std::to_string(b.cmd_id),
                                  mid, cnt, /*allow_c2c=*/false);
                    if (b.sys.tsk_eu_typ == SysEuType::SendMsg) send_counts[mid]++;
                    else wait_counts[mid]++;
                }
            }
            for (const auto& g : gdma_streams[c]) {
                if (opts.check_dep_deadlock) {
                    const uint32_t dep_chk = (g.kind == GdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                    if (dep_chk > bdc_streams[c].size()) {
                        add_err("Gate3[Dep] Core" + std::to_string(c) + " GDMA#" +
                                std::to_string(g.cmd_id) + " dep_bdc=" + std::to_string(dep_chk) +
                                " exceeds bdc_count=" + std::to_string(bdc_streams[c].size()));
                    }
                }
                if (opts.check_msg_sync && g.kind == GdmaKind::Sys &&
                    (g.sys.sp_func == DmaSysSpFunc::SendMsg || g.sys.sp_func == DmaSysSpFunc::WaitMsg)) {
                    const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                    const uint8_t cnt = static_cast<uint8_t>((g.sys.constant_value >> 16) & 0x7Fu);
                    rep.total_msg_sync_ops++;
                    check_msg_cnt("Core" + std::to_string(c) + " GDMA#" + std::to_string(g.cmd_id),
                                  mid, cnt, /*allow_c2c=*/true);
                    if (g.sys.sp_func == DmaSysSpFunc::SendMsg) send_counts[mid]++;
                    else wait_counts[mid]++;
                }
            }
        }
        if (opts.check_msg_sync && has_cdma) {
            for (const auto& cd : cdma_stream) {
                if (cd.kind == CdmaKind::Sys &&
                    (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg ||
                     cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg)) {
                    const uint16_t mid = cd.sys.msg_id;
                    const uint8_t cnt = cd.sys.msg_cnt;
                    rep.total_msg_sync_ops++;
                    check_msg_cnt("CDMA#" + std::to_string(cd.cmd_id), mid, cnt, /*allow_c2c=*/true);
                    if (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) send_counts[mid]++;
                    else wait_counts[mid]++;
                }
            }
        }

        if (opts.check_msg_sync) {
            for (uint32_t mid = 0; mid < 512u; ++mid) {
                if (send_counts[mid] != wait_counts[mid]) {
                    add_err("Gate3[MsgSync] msg_id=" + std::to_string(mid) +
                            " send/wait imbalance: sends=" + std::to_string(send_counts[mid]) +
                            " waits=" + std::to_string(wait_counts[mid]));
                }
                const uint32_t divisor = msg_cnt_seen[mid] ? msg_cnt_seen[mid] : expected_engines;
                if (divisor > 0 && (send_counts[mid] % divisor) != 0u) {
                    add_err("Gate3[MsgSync] msg_id=" + std::to_string(mid) +
                            " send_count=" + std::to_string(send_counts[mid]) +
                            " is not a multiple of cnt=" + std::to_string(divisor));
                }
            }
        }

        // Exact symbolic scheduler simulation proving zero deadlock across all (2*num_cores + cdma) engines
        if (rep.errors.empty()) {
            std::array<size_t, kCoreNum> bdc_pc{};
            std::array<size_t, kCoreNum> gdma_pc{};
            size_t cdma_pc = 0;
            std::array<uint32_t, 512> total_sends{};
            // Per-engine (core*2 + {0=BDC,1=GDMA}, plus slot kCoreNum*2 for CDMA) wait round per msg_id
            std::array<std::array<uint32_t, 512>, kCoreNum * 2u + 1u> wait_round{};

            while (true) {
                bool progressed = false;
                bool any_active = false;
                for (uint32_t c = 0; c < topo.num_cores; ++c) {
                    if (bdc_pc[c] < bdc_streams[c].size()) {
                        any_active = true;
                        const auto& b = bdc_streams[c][bdc_pc[c]];
                        const uint32_t req_gdma =
                            (b.kind == BdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                        bool ready = (gdma_pc[c] >= req_gdma);
                        if (ready && b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                            const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                            const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                            const uint32_t eng = c * 2u;
                            ready = (total_sends[mid] >= (wait_round[eng][mid] + 1u) * cnt);
                            if (ready) wait_round[eng][mid]++;
                        } else if (ready && b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                            const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                            total_sends[mid]++;
                        }
                        if (ready) {
                            bdc_pc[c]++;
                            progressed = true;
                        }
                    }

                    if (gdma_pc[c] < gdma_streams[c].size()) {
                        any_active = true;
                        const auto& g = gdma_streams[c][gdma_pc[c]];
                        const uint32_t req_bdc =
                            (g.kind == GdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                        bool ready = (bdc_pc[c] >= req_bdc);
                        if (ready && g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                            const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                            const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                            const uint32_t eng = c * 2u + 1u;
                            ready = (total_sends[mid] >= (wait_round[eng][mid] + 1u) * cnt);
                            if (ready) wait_round[eng][mid]++;
                        } else if (ready && g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                            const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                            total_sends[mid]++;
                        }
                        if (ready) {
                            gdma_pc[c]++;
                            progressed = true;
                        }
                    }
                }
                if (has_cdma && cdma_pc < cdma_stream.size()) {
                    any_active = true;
                    const auto& cd = cdma_stream[cdma_pc];
                    bool ready = true;
                    if (cd.kind == CdmaKind::Sys && cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg) {
                        const uint16_t mid = cd.sys.msg_id;
                        const uint32_t cnt = cd.sys.msg_cnt;
                        const uint32_t eng = kCoreNum * 2u;
                        ready = (total_sends[mid] >= (wait_round[eng][mid] + 1u) * cnt);
                        if (ready) wait_round[eng][mid]++;
                    } else if (cd.kind == CdmaKind::Sys && cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) {
                        total_sends[cd.sys.msg_id]++;
                    }
                    if (ready) {
                        cdma_pc++;
                        progressed = true;
                    }
                }
                if (!any_active) break;
                if (!progressed) {
                    std::ostringstream oss;
                    oss << "Gate3[Deadlock]: Symbolic scheduler stalled:";
                    for (uint32_t c = 0; c < topo.num_cores; ++c) {
                        oss << " C" << c << "(bdc=" << bdc_pc[c] << "/" << bdc_streams[c].size()
                            << ",gdma=" << gdma_pc[c] << "/" << gdma_streams[c].size() << ")";
                    }
                    if (has_cdma) {
                        oss << " CDMA(" << cdma_pc << "/" << cdma_stream.size() << ")";
                    }
                    add_err(oss.str());
                    break;
                }
            }
        }
    }

    // Gate 4: 45-bit PatchTable Integrity Audit
    if (opts.check_patch_table) {
        const auto& patches = cmd_buf.patch_table();
        rep.total_patch_slots = static_cast<uint32_t>(patches.size());
        for (size_t i = 0; i < patches.size(); ++i) {
            const auto& slot = patches[i];
            if (slot.core_id >= topo.num_cores) {
                add_err("Gate4[Patch] slot[" + std::to_string(i) + "] core_id=" +
                        std::to_string(slot.core_id) + " >= num_cores=" +
                        std::to_string(topo.num_cores));
                continue;
            }
            const auto it = gdma_by_offset[slot.core_id].find(slot.gdma_byte_offset);
            if (it == gdma_by_offset[slot.core_id].end()) {
                add_err("Gate4[Patch] slot[" + std::to_string(i) + "] core=" +
                        std::to_string(slot.core_id) + " gdma_byte_offset=" +
                        std::to_string(slot.gdma_byte_offset) +
                        " does not point to any decoded GDMA descriptor start");
                continue;
            }
            const DecodedGdma* g = it->second;
            if (g->kind != GdmaKind::Tensor && g->kind != GdmaKind::Matrix && g->kind != GdmaKind::Gather) {
                add_err("Gate4[Patch] slot[" + std::to_string(i) + "] points to non-transfer GDMA opcode " +
                        std::to_string(g->cmd_type));
                continue;
            }
            const uint64_t cur_addr = cmd_buf.read_patched_addr(slot);
            const uint8_t cur_tag = extract_tag(cur_addr);
            if (cur_tag == 0u || cur_tag > kTagLocalMem) {
                add_err("Gate4[Patch] slot[" + std::to_string(i) + "] corrupted tag=" +
                        std::to_string(cur_tag));
            }
            // Verify high reserved bits above bit 44 in the 64-bit address word are untouched (0)
            const uint8_t* raw = cmd_buf.core(slot.core_id).gdma_data() + slot.gdma_byte_offset;
            const size_t bit_off = slot.is_dst ? DmaTensorDesc::kDstAddrBitOffset
                                               : DmaTensorDesc::kSrcAddrBitOffset;
            const uint64_t high19 = read_bits(raw, DmaTensorDesc::kSize, bit_off + 45u, 19u);
            if (high19 != 0ULL) {
                std::ostringstream oss;
                oss << "Gate4[Patch] slot[" << i << "] upper 19 bits above 45-bit address are non-zero: 0x"
                    << std::hex << high19;
                add_err(oss.str());
            }
        }
    }

    rep.ok = rep.errors.empty();
    return rep;
}

VerifyReport verify_multi_fullnet(const MultiCoreCmdBuffer& cmd_buf,
                                  const MultiFullnetRequest& req,
                                  const VerifyOptions& opts) {
    std::vector<TensorBinding> all_bindings = req.inputs;
    all_bindings.insert(all_bindings.end(), req.outputs.begin(), req.outputs.end());
    VerifyReport rep = verify_cmd_buffer(cmd_buf, all_bindings, opts);
    if (req.num_cores != cmd_buf.num_cores()) {
        rep.errors.push_back("MultiFullnetRequest num_cores mismatch");
        rep.ok = false;
    }
    try {
        auto payload = build_multi_fullnet_payload(req);
        if (payload.size() > kMaxMultiFullnetPayloadBytes) {
            rep.errors.push_back("MultiFullnet payload exceeds 8192B TPU coprocessor limit");
            rep.ok = false;
        }
    } catch (const std::exception& e) {
        rep.errors.push_back(std::string("build_multi_fullnet_payload failed: ") + e.what());
        rep.ok = false;
    }
    return rep;
}

} // namespace cv84x6
