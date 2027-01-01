#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/gguf.hpp"
#include "pointwise.hpp"
#include "cv84x6/jit_ops.hpp"
#include "indexed_load.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <string>

namespace cv84x6 {

namespace {

inline uint32_t align64(uint32_t x) {
    return align_up(x, 64u);
}

inline uint32_t bf16_eu_stride(uint32_t w) {
    return align_up(w, kEuBytes / 2u); // EU_NUM(BF16) = 16
}

inline uint32_t u8_eu_stride(uint32_t w_bytes) {
    return align_up(w_bytes, kEuBytes); // EU_NUM(U8) = 32
}

inline bool is_split_plane_bits(uint32_t weight_bits) {
    return weight_bits == 5u || weight_bits == 6u;
}

inline uint32_t plane0_k_bytes_for(uint32_t K, uint32_t weight_bits) {
    return (weight_bits == 8u) ? K : (K / 2u);
}

inline uint32_t plane1_k_bytes_for(uint32_t K, uint32_t weight_bits) {
    if (weight_bits == 5u) return K / 8u;
    if (weight_bits == 6u) return K / 4u;
    return 0u;
}

enum class W5Layout : uint8_t {
    Full256 = 0, // K % 256 == 0: 256-elem superblocks (128B lo + 32B hi)
    Half128 = 1, // K % 256 == 128: 128-elem half-blocks (64B lo + 16B nibble-packed hi)
    Block32 = 2, // K % 128 != 0 (K % 32 == 0, e.g. K=704): 32-elem blocks (16B verbatim qs + 4B transposed hi)
};

inline W5Layout w5_layout_for_k(uint32_t K) {
    if ((K % 256u) == 0) return W5Layout::Full256;
    if ((K % 128u) == 0) return W5Layout::Half128;
    return W5Layout::Block32;
}

struct LmemPlan {
    uint32_t x_addr[2] = {0, 0};       // Ping-pong X when K-tiling (single x_addr[0] when tk==K)
    uint32_t y_out_addr[2] = {0, 0};   // Ping-pong output Y
    uint32_t y_t_addr = 0;             // M==1 transpose scratch [1, tn, 1, 1] BF16
    uint32_t y_part_addr = 0;          // Partial K-tile scratch (only used when tk < K)
    uint32_t y_all_base_addr = 0;      // K-outer resident-Y array [num_n_tiles][tm, tn] BF16
    uint32_t y_all_slot_stride = 0;    // Byte stride per N-tile slot in y_all_base_addr
    uint32_t w_addr[2] = {0, 0};       // Ping-pong raw W4/W8 or Plane 0 W_lo4 (W5/W6)
    uint32_t w_hi_addr[2] = {0, 0};    // Ping-pong Plane 1 W_hi1 (W5) or W_hi2 (W6)
    uint32_t u8_q_addr = 0;            // Unpacked UINT8/INT8 [1, tn, 1, tk] scratch for W5/W6
    uint32_t q_addr[2] = {0, 0};       // Ping-pong scale_zp (or single preloaded q_addr[0])
    uint32_t dq_addr = 0;              // Dequantized BF16 weight [1, tn, 1, tk] (also aliases u8_h)
    uint32_t dq_stride = 0;            // Offset of the odd stripe's BF16 tile
    uint32_t total_bytes = 0;
};

LmemPlan layout_lmem(uint32_t tm, uint32_t tk, uint32_t tn,
                     uint32_t max_core_n, uint32_t K,
                     uint32_t group_size, uint32_t weight_bits,
                     bool decode_path, bool preload_all_q,
                     bool k_outer_resident_y = false, bool reuse_split_low = false,
                     uint16_t sym_zp_bf16 = 0) {
    LmemPlan p;
    uint32_t cursor = 0;

    const bool multi_k = (tk < K);
    const uint32_t tk_p0 = plane0_k_bytes_for(tk, weight_bits);
    const uint32_t tk_p1 = plane1_k_bytes_for(tk, weight_bits);
    const bool needs_u8q = (tk_p1 > 0) || is_mxfp4_weight(weight_bits, sym_zp_bf16);
    const uint32_t ng_tile = tk / group_size;
    const uint32_t ng_total = K / group_size;

    const uint32_t x_lanes = div_up(tm, kNpuNum);
    const uint32_t x_one = align64(x_lanes * bf16_eu_stride(tk) * 2u);
    p.x_addr[0] = cursor;
    cursor += x_one;
    if (multi_k && !k_outer_resident_y) {
        p.x_addr[1] = cursor;
        cursor += x_one;
    } else {
        p.x_addr[1] = p.x_addr[0];
    }

    const uint32_t w_lanes = div_up(tn, kNpuNum);
    const uint32_t w_one = align64(w_lanes * u8_eu_stride(tk_p0));
    const uint32_t dq_bytes = align64(w_lanes * bf16_eu_stride(tk) * 2u);
    p.w_addr[0] = cursor;
    if (reuse_split_low) {
        // [even low | shared scratch | odd low]. The first two unpack
        // instructions consume the current low plane before writing u8_h.
        // Its BF16 tile may then overlap that plane, never the concurrent
        // DMA into the other end. Both high planes stay separate.
        assert(tk_p1 && !preload_all_q && (!multi_k || k_outer_resident_y));
        p.dq_addr = cursor;
        p.dq_stride = w_one;
        cursor += dq_bytes;
    } else {
        cursor += w_one;
    }
    p.w_addr[1] = cursor;
    cursor += w_one;

    if (tk_p1 > 0) {
        const uint32_t whi_one = align64(w_lanes * u8_eu_stride(tk_p1));
        p.w_hi_addr[0] = cursor;
        cursor += whi_one;
        p.w_hi_addr[1] = cursor;
        cursor += whi_one;
    }
    if (needs_u8q) {
        const uint32_t u8q_bytes = align64(w_lanes * u8_eu_stride(tk));
        p.u8_q_addr = cursor;
        cursor += u8q_bytes;
    }

    if (preload_all_q) {
        const uint32_t q_all_lanes = div_up(max_core_n, kNpuNum);
        const uint32_t q_all_bytes = align64(q_all_lanes * ng_total * 4u);
        p.q_addr[0] = cursor;
        p.q_addr[1] = cursor;
        cursor += q_all_bytes;
    } else {
        const uint32_t q_one = align64(w_lanes * ng_tile * 4u);
        p.q_addr[0] = cursor;
        cursor += q_one;
        p.q_addr[1] = cursor;
        cursor += q_one;
    }

    if (!reuse_split_low) {
        p.dq_addr = cursor;
        cursor += dq_bytes;
    }

    if (k_outer_resident_y) {
        assert(!decode_path);
        const uint32_t num_n_tiles = div_up(max_core_n, tn);
        const uint32_t y_one = align64(x_lanes * bf16_eu_stride(tn) * 2u);
        p.y_all_base_addr = cursor;
        p.y_all_slot_stride = y_one;
        cursor += num_n_tiles * y_one;
        // The unpacked integers are dead after dequantization. The
        // partial product is consumed before the next stripe unpacks.
        if (reuse_split_low && y_one <= w_lanes * tk) {
            p.y_part_addr = p.u8_q_addr;
        } else {
            p.y_part_addr = cursor;
            cursor += y_one;
        }
    } else if (decode_path) {
        assert(tm <= kNpuNum);
        // Y_T: [1, tn, 1, tm] BF16 -> for tm <= 16, bf16_eu_stride(tm)*2 == kEuBytes (32B)
        const uint32_t yt_one = align64(w_lanes * kEuBytes);
        p.y_t_addr = cursor;
        cursor += yt_one;
        if (multi_k) {
            p.y_part_addr = cursor;
            cursor += yt_one;
        }
        // Y_out: [1, tm, 1, tn] BF16 -> x_lanes == 1 * align_up(tn, 16) * 2
        const uint32_t y_one = align64(bf16_eu_stride(tn) * 2u);
        p.y_out_addr[0] = cursor;
        cursor += y_one;
        p.y_out_addr[1] = cursor;
        cursor += y_one;
    } else {
        // Y_out: [1, tm, 1, tn] BF16
        const uint32_t y_one = align64(x_lanes * bf16_eu_stride(tn) * 2u);
        p.y_out_addr[0] = cursor;
        cursor += y_one;
        p.y_out_addr[1] = cursor;
        cursor += y_one;
        if (multi_k) {
            p.y_part_addr = cursor;
            cursor += y_one;
        }
    }

    p.total_bytes = cursor;
    return p;
}

void validate_config(const Dq2MatMulConfig& cfg) {
    if (cfg.M == 0 || cfg.K == 0 || cfg.N == 0) {
        throw std::invalid_argument("Dq2MatMulConfig M, K, N must be > 0");
    }
    if (cfg.weight_bits != 4 && cfg.weight_bits != 5 &&
        cfg.weight_bits != 6 && cfg.weight_bits != 8) {
        throw std::invalid_argument("Dq2MatMulConfig weight_bits must be 4, 5, 6, or 8");
    }
    if (cfg.group_size != 32 && cfg.group_size != 64 &&
        cfg.group_size != 128 && cfg.group_size != 256 &&
        !is_nvfp4_weight(cfg.weight_bits, cfg.sym_zp_bf16, cfg.group_size)) {
        throw std::invalid_argument("Dq2MatMulConfig group_size must be 32/64/128/256 (or 16 for NVFP4)");
    }
    if (cfg.K % cfg.group_size != 0) {
        throw std::invalid_argument("Dq2MatMulConfig K must be a multiple of group_size");
    }
    if (cfg.weight_bits == 6u && (cfg.K % 128u) != 0) {
        throw std::invalid_argument("Dq2MatMulConfig K must be a multiple of 128 for W6");
    }
    if (cfg.weight_bits == 5u && (cfg.K % 32u) != 0) {
        throw std::invalid_argument("Dq2MatMulConfig K must be a multiple of 32 for W5");
    }
}

void partition_n_cores(uint32_t N, uint32_t num_cores,
                       uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        out_start[c] = 0;
        out_len[c] = 0;
    }
    uint32_t pos = 0;
    if (N >= num_cores * kNpuNum) {
        // Keep cores [0..num_cores-2] at full 16-lane multiples and place any unaligned
        // N-tail (N % 16) on the final core so core start offsets remain 16-aligned.
        uint32_t blocks = N / kNpuNum;
        uint32_t tail = N % kNpuNum;
        uint32_t base = blocks / num_cores;
        uint32_t rem = blocks % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = (base + (c < rem ? 1u : 0u)) * kNpuNum;
            if (c + 1u == num_cores) len += tail;
            out_start[c] = pos;
            out_len[c] = len;
            pos += len;
        }
    } else {
        uint32_t base = N / num_cores;
        uint32_t rem = N % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = base + (c < rem ? 1u : 0u);
            out_start[c] = pos;
            out_len[c] = len;
            pos += len;
        }
    }
    assert(pos == N);
}

DmaTensorDesc make_s2l_x(uint32_t tm, uint32_t tk, uint32_t K,
                         uint8_t tag_x, uint64_t off_x,
                         uint32_t m_off, uint32_t k_off,
                         uint32_t dst_lmem) {
    uint32_t tk_eu = bf16_eu_stride(tk);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Bf16;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tm);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(tk);
    d.src_nstride = tm * K;
    d.src_cstride = K;
    d.src_hstride = K;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tm);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(tk);
    d.dst_nstride = div_up(tm, kNpuNum) * tk_eu;
    d.dst_cstride = tk_eu;
    d.dst_hstride = tk_eu;
    d.dst_wstride = 1;

    uint64_t byte_off = (static_cast<uint64_t>(m_off) * K + k_off) * 2ULL;
    d.src_addr = make_tagged_addr(tag_x, off_x + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_weight(uint32_t tn, uint32_t tk_bytes, uint32_t K_bytes,
                              uint8_t tag_w, uint64_t off_w,
                              uint32_t n_off, uint32_t k_byte_off,
                              uint32_t dst_lmem) {
    uint32_t tk_eu = u8_eu_stride(tk_bytes);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Int8;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tn);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(tk_bytes);
    d.src_nstride = tn * K_bytes;
    d.src_cstride = K_bytes;
    d.src_hstride = K_bytes;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tn);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(tk_bytes);
    d.dst_nstride = div_up(tn, kNpuNum) * tk_eu;
    d.dst_cstride = tk_eu;
    d.dst_hstride = tk_eu;
    d.dst_wstride = 1;

    uint64_t byte_off = static_cast<uint64_t>(n_off) * K_bytes + k_byte_off;
    d.src_addr = make_tagged_addr(tag_w, off_w + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_weight_lane_major(uint32_t tn, uint32_t slice_n, uint32_t K_bytes,
                                         uint8_t tag_w, uint64_t off_w,
                                         uint32_t n_off, uint32_t dst_lmem) {
    assert((tn % kNpuNum) == 0 && (slice_n % kNpuNum) == 0 && (n_off % kNpuNum) == 0);
    assert((K_bytes % kEuBytes) == 0);
    const uint32_t row_u32 = K_bytes / 4u;
    const uint32_t w_u32 = (tn / kNpuNum) * row_u32;
    const uint32_t src_cstr_u32 = (slice_n / kNpuNum) * row_u32;
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Int32;
    d.src_nsize = 1;
    d.src_csize = kNpuNum;
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w_u32);
    d.src_nstride = kNpuNum * src_cstr_u32;
    d.src_cstride = src_cstr_u32;
    d.src_hstride = src_cstr_u32;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = kNpuNum;
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w_u32);
    d.dst_nstride = w_u32;
    d.dst_cstride = w_u32;
    d.dst_hstride = w_u32;
    d.dst_wstride = 1;

    const uint64_t byte_off = static_cast<uint64_t>(n_off / kNpuNum) * K_bytes;
    d.src_addr = make_tagged_addr(tag_w, off_w + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_scale_zp_lane_major(uint32_t tn, uint32_t slice_n, uint32_t ng_total,
                                           uint8_t tag_q, uint64_t off_q,
                                           uint32_t n_off, uint32_t dst_lmem,
                                           uint16_t sym_zp_bf16 = 0) {
    assert((tn % kNpuNum) == 0 && (slice_n % kNpuNum) == 0 && (n_off % kNpuNum) == 0);
    const bool sym2b = (sym_zp_bf16 != 0);
    const uint32_t w_elems = (tn / kNpuNum) * ng_total;
    const uint32_t src_cstr = (slice_n / kNpuNum) * ng_total;
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = sym2b ? DmaFormat::Int16 : DmaFormat::Int32;
    d.src_nsize = 1;
    d.src_csize = kNpuNum;
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w_elems);
    d.src_nstride = kNpuNum * src_cstr;
    d.src_cstride = src_cstr;
    d.src_hstride = src_cstr;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = kNpuNum;
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w_elems);
    d.dst_nstride = w_elems;
    d.dst_cstride = w_elems;
    d.dst_hstride = w_elems;
    d.dst_wstride = 1;

    const uint64_t elem_b = sym2b ? 2ULL : 4ULL;
    const uint64_t byte_off = static_cast<uint64_t>(n_off / kNpuNum) * ng_total * elem_b;
    d.src_addr = make_tagged_addr(tag_q, off_q + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_scale_zp(uint32_t tn, uint32_t ng_tile, uint32_t ng_total,
                                uint8_t tag_q, uint64_t off_q,
                                uint32_t n_off, uint32_t grp_off,
                                uint32_t dst_lmem, uint16_t sym_zp_bf16 = 0) {
    // dq2 opd1 uses Layout.compact (NO EU padding on w!).
    // When sym_zp_bf16 != 0, DDR stores 2B uint16_t scale_bf16 (expanded to 4B in LMEM before dq2).
    const bool sym2b = (sym_zp_bf16 != 0);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = sym2b ? DmaFormat::Int16 : DmaFormat::Int32;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tn);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(ng_tile);
    d.src_nstride = tn * ng_total;
    d.src_cstride = ng_total;
    d.src_hstride = ng_total;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tn);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(ng_tile);
    d.dst_nstride = div_up(tn, kNpuNum) * ng_tile;
    d.dst_cstride = ng_tile;
    d.dst_hstride = ng_tile;
    d.dst_wstride = 1;

    const uint64_t elem_b = sym2b ? 2ULL : 4ULL;
    const uint64_t byte_off = (static_cast<uint64_t>(n_off) * ng_total + grp_off) * elem_b;
    d.src_addr = make_tagged_addr(tag_q, off_q + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_l2s_y(uint32_t tm, uint32_t tn, uint32_t N,
                         uint32_t src_lmem,
                         uint8_t tag_y, uint64_t off_y,
                         uint32_t m_off, uint32_t n_off) {
    uint32_t tn_eu = bf16_eu_stride(tn);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Bf16;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tm);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(tn);
    d.src_nstride = div_up(tm, kNpuNum) * tn_eu;
    d.src_cstride = tn_eu;
    d.src_hstride = tn_eu;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tm);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(tn);
    d.dst_nstride = 1;
    d.dst_cstride = N;
    d.dst_hstride = 1;
    d.dst_wstride = 1;

    uint64_t byte_off = (static_cast<uint64_t>(m_off) * N + n_off) * 2ULL;
    d.src_addr = make_lmem_dma_addr(src_lmem);
    d.dst_addr = make_tagged_addr(tag_y, off_y + byte_off);
    return d;
}

RqDqDesc make_dq2_op(uint32_t tn, uint32_t tk, uint32_t group_size,
                     uint32_t weight_bits, bool weight_signed,
                     uint32_t w_lmem, uint32_t q_lmem, uint32_t dq_lmem) {
    RqDqDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 4;
    d.tsk_eu_typ = RqDqEuType::Dq2;
    d.opt_opd0_prec = (weight_bits == 4) ? TiuPrec::Int4 : TiuPrec::Int8;
    d.opt_opd0_sign = weight_signed ? 1 : 0;
    d.opt_res0_prec = TiuPrec::Bf16;
    d.opt_res0_sign = 1;
    d.opd2_n_str = RqDqDesc::encode_dq2_gsize(group_size);
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(tn);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(tk);
    d.opd0_addr = w_lmem;
    d.opd1_addr = q_lmem;
    d.res0_addr = dq_lmem;
    return d;
}

Mm2Desc make_mm2_nt(uint32_t left_rows, uint32_t inner_k, uint32_t right_rows,
                    uint32_t left_lmem, uint32_t right_lmem, uint32_t out_lmem,
                    bool accumulate, TiuPrec res_prec = TiuPrec::Bf16) {
    Mm2Desc d;
    d.cmd_short = 1;
    d.tsk_typ = 2;
    d.tsk_eu_typ = Mm2EuType::NT;
    d.opt_opd0_prec = TiuPrec::Bf16;
    d.opt_opd1_prec = TiuPrec::Bf16;
    d.opt_res0_prec = res_prec;
    d.opt_opd2_prec = TiuPrec::Fp32;
    d.opt_opd0_sign = 1;
    d.opt_opd1_sign = 1;
    d.opt_res0_sign = 1;
    d.opt_opd2_const = 1;
    d.opt_opd5_const = 1;
    d.opt_res_add = accumulate ? 1 : 0;
    d.res0_c = static_cast<uint16_t>(left_rows);
    d.res0_w = static_cast<uint16_t>(right_rows);
    d.opd1_c = static_cast<uint16_t>(right_rows);
    d.opd1_w = static_cast<uint16_t>(inner_k);
    d.opd0_addr = left_lmem;
    d.opd1_addr = right_lmem;
    d.res0_addr = out_lmem;
    return d;
}

CwBcDesc make_wc_ts_2d(uint32_t tm, uint32_t tn, uint32_t src_lmem, uint32_t dst_lmem) {
    CwBcDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 5;
    d.tsk_eu_typ = CwBcEuType::WcTs;
    d.opt_res0_prec = TiuPrec::Bf16;
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(tm);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(tn);
    d.opd0_c = static_cast<uint16_t>(tn);
    d.opd0_w = static_cast<uint16_t>(tm);
    d.opd0_addr = src_lmem;
    d.res0_addr = dst_lmem;
    return d;
}

ArDesc make_bf16_add_2d(uint32_t rows, uint32_t cols,
                        uint32_t dst_lmem, uint32_t src0_lmem, uint32_t src1_lmem) {
    ArDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 3;
    d.tsk_eu_typ = ArEuType::Add;
    d.tsk_opd_num = 2;
    d.opt_res0_prec = TiuPrec::Bf16;
    d.opt_opd0_prec = TiuPrec::Bf16;
    d.opt_opd1_prec = TiuPrec::Bf16;
    d.opt_res0_sign = 1;
    d.opt_opd0_sign = 1;
    d.opt_opd1_sign = 1;
    d.short_res0_str = ShortStride::AlignEu;
    d.short_opd0_str = ShortStride::AlignEu;
    d.short_opd1_str = ShortStride::AlignEu;
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(rows);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(cols);
    d.res0_addr = dst_lmem;
    d.opd0_addr = src0_lmem;
    d.opd1_addr = src1_lmem;
    return d;
}

// Expand 2B compact scale_bf16 [1, tn, 1, ng] in q_lmem -> 4B u32 (scale_bf16 << 16 | sym_zp_bf16)
// in q_lmem using dq_lmem as temporary u32 scratch (dq_lmem is 16x larger and dead before dq2).
// Bit-exact with 4B scale_zp (0 precision loss, verified on CV84X6 silicon).
void emit_expand_sym_scale_2b_lmem(CoreCmdStream& st, uint32_t tn, uint32_t ng,
                                   uint16_t sym_zp_bf16, uint32_t q_lmem, uint32_t dq_lmem) {
    // Hardware sAR accepts AlignEu (0) or UserStride (3), NEVER Compact (1).
    // When ng % 16 == 0, AlignEu has zero EU padding for both u16 and u32 (matches dq2 compact layout).
    // Otherwise use UserStride (c_str = ng, h_str = ng, w_str = 1) so any ng >= 1 stays compact.
    const bool use_align_eu = ((ng % 16u) == 0);
    const ShortStride str_mode = use_align_eu ? ShortStride::AlignEu : ShortStride::UserStride;

    // 1. Cast u16 -> u32: dq_lmem = (u32)q_lmem
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Cast;
        a.tsk_opd_num = 1;
        a.opt_res0_prec = TiuPrec::Int32;
        a.opt_opd0_prec = TiuPrec::Int16;
        a.opt_res0_sign = 0;
        a.opt_opd0_sign = 0;
        a.short_res0_str = str_mode;
        a.short_opd0_str = str_mode;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = 1;
        a.res0_w = static_cast<uint16_t>(ng);
        a.res0_addr = dq_lmem;
        a.opd0_addr = q_lmem;
        if (!use_align_eu) {
            a.res0_c_str = ng; a.res0_h_str = ng; a.res0_w_str = 1;
            a.opd0_c_str = ng; a.opd0_h_str = ng; a.opd0_w_str = 1;
        }
        st.emit_ar(a);
    }
    // 2. LogicShift u32 << 16: q_lmem = dq_lmem << 16
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::LogicShift;
        a.tsk_opd_num = 2;
        a.opt_opd1_const = 1;
        a.opt_res0_prec = TiuPrec::Int32;
        a.opt_opd0_prec = TiuPrec::Int32;
        a.opt_opd1_prec = TiuPrec::Int8;
        a.opt_res0_sign = 0;
        a.opt_opd0_sign = 0;
        a.opt_opd1_sign = 1;
        a.short_res0_str = str_mode;
        a.short_opd0_str = str_mode;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = 1;
        a.res0_w = static_cast<uint16_t>(ng);
        a.res0_addr = q_lmem;
        a.opd0_addr = dq_lmem;
        a.opd1_addr = 16u;
        if (!use_align_eu) {
            a.res0_c_str = ng; a.res0_h_str = ng; a.res0_w_str = 1;
            a.opd0_c_str = ng; a.opd0_h_str = ng; a.opd0_w_str = 1;
        }
        st.emit_ar(a);
    }
    // 3. Bitwise OR const sym_zp_bf16: q_lmem |= sym_zp_bf16
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Or;
        a.tsk_opd_num = 2;
        a.opt_opd1_const = 1;
        a.opt_res0_prec = TiuPrec::Int32;
        a.opt_opd0_prec = TiuPrec::Int32;
        a.opt_opd1_prec = TiuPrec::Int32;
        a.opt_res0_sign = 0;
        a.opt_opd0_sign = 0;
        a.opt_opd1_sign = 0;
        a.short_res0_str = str_mode;
        a.short_opd0_str = str_mode;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = 1;
        a.res0_w = static_cast<uint16_t>(ng);
        a.res0_addr = q_lmem;
        a.opd0_addr = q_lmem;
        a.opd1_addr = static_cast<uint32_t>(sym_zp_bf16);
        if (!use_align_eu) {
            a.res0_c_str = ng; a.res0_h_str = ng; a.res0_w_str = 1;
            a.opd0_c_str = ng; a.opd0_h_str = ng; a.opd0_w_str = 1;
        }
        st.emit_ar(a);
    }
}

// Emit LMEM online bit-unpack + dequant for W4/W5/W6/W8/MXFP4 into BF16 dq_lmem [1, tn, 1, tk].
// For W5/W6/MXFP4, dq_lmem temporarily aliases unpack scratch before dq2 writes BF16 output.
void emit_dequant_weight_tile(CoreCmdStream& st, uint32_t tn, uint32_t tk,
                              uint32_t group_size, uint32_t weight_bits, bool weight_signed,
                              uint32_t w_lo_lmem, uint32_t w_hi_lmem,
                              uint32_t u8_q_lmem, uint32_t q_lmem, uint32_t dq_lmem,
                              uint16_t sym_zp_bf16 = 0, bool scale_preexpanded = false,
                              W5Layout w5_layout = W5Layout::Full256) {
    auto emit_u8_const_strided = [&](ArEuType op, uint32_t h, uint32_t w,
                                     uint32_t dst, uint32_t r_cstr, uint32_t r_hstr,
                                     uint32_t src0, uint32_t s0_cstr, uint32_t s0_hstr,
                                     uint8_t imm, bool opd1_signed) {
        ArDesc a;
        a.tsk_eu_typ = op;
        a.tsk_opd_num = 2;
        a.opt_opd1_const = 1;
        a.opt_res0_prec = TiuPrec::Int8;
        a.opt_opd0_prec = TiuPrec::Int8;
        a.opt_opd1_prec = TiuPrec::Int8;
        a.opt_res0_sign = 0;
        a.opt_opd0_sign = 0;
        a.opt_opd1_sign = opd1_signed ? 1u : 0u;
        if (op == ArEuType::LogicShift) {
            a.opd2_n_str = 3u; // RM_DOWN: exact bit truncation on right shifts (no rounding!)
        }
        a.short_res0_str = ShortStride::UserStride;
        a.short_opd0_str = ShortStride::UserStride;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = static_cast<uint16_t>(h);
        a.res0_w = static_cast<uint16_t>(w);
        a.res0_addr = dst;
        a.opd0_addr = src0;
        a.opd1_addr = imm;
        a.res0_n_str = 0;
        a.res0_c_str = r_cstr;
        a.res0_h_str = r_hstr;
        a.res0_w_str = 1;
        a.opd0_n_str = 0;
        a.opd0_c_str = s0_cstr;
        a.opd0_h_str = s0_hstr;
        a.opd0_w_str = 1;
        st.emit_ar(a);
    };

    if (!is_split_plane_bits(weight_bits)) {
        if (is_nvfp4_weight(weight_bits, sym_zp_bf16, group_size)) {
            assert(group_size == 16u && (tk % 32u) == 0);
            // Verbatim GGUF block_nvfp4 nibbles: 8 bytes -> 16 weights per sub-block
            // (low nibbles = [0..7], high nibbles = [8..15]), lossless UE4M3->BF16 scale per 16 elems.
            const uint32_t s0_cstr = u8_eu_stride(tk / 2u);
            emit_u8_const_strided(ArEuType::And, tk / 16u, 8u,
                                  u8_q_lmem, tk, 16u,
                                  w_lo_lmem, s0_cstr, 8u, 0x0fu, false);
            emit_u8_const_strided(ArEuType::LogicShift, tk / 16u, 8u,
                                  u8_q_lmem + 8u, tk, 16u,
                                  w_lo_lmem, s0_cstr, 8u, static_cast<uint8_t>(-4), true);

            // Decode FP4 E2M1 nibble u in [0..15] -> signed INT8 kvalues_mxfp4[u] in [-12..+12]
            const uint32_t t1 = dq_lmem;
            const uint32_t t2 = dq_lmem + div_up(tn, kNpuNum) * u8_eu_stride(tk);
            auto emit_i8_imm = [&](ArEuType op, uint32_t dst, uint32_t src0, uint8_t imm,
                                   bool is_signed = false, bool opd1_signed = false) {
                ArDesc a;
                a.tsk_eu_typ = op;
                a.tsk_opd_num = 2;
                a.opt_opd1_const = 1;
                a.opt_res0_prec = TiuPrec::Int8;
                a.opt_opd0_prec = TiuPrec::Int8;
                a.opt_opd1_prec = TiuPrec::Int8;
                a.opt_res0_sign = is_signed ? 1u : 0u;
                a.opt_opd0_sign = is_signed ? 1u : 0u;
                a.opt_opd1_sign = (is_signed || opd1_signed) ? 1u : 0u;
                if (op == ArEuType::LogicShift) a.opd2_n_str = 3u;
                a.res0_n = 1;
                a.res0_c = static_cast<uint16_t>(tn);
                a.res0_h = 1;
                a.res0_w = static_cast<uint16_t>(tk);
                a.res0_addr = dst;
                a.opd0_addr = src0;
                a.opd1_addr = imm;
                st.emit_ar(a);
            };
            auto emit_i8_bin = [&](ArEuType op, uint32_t dst, uint32_t src0, uint32_t src1,
                                   bool is_signed = false) {
                ArDesc a;
                a.tsk_eu_typ = op;
                a.tsk_opd_num = 2;
                a.opt_res0_prec = TiuPrec::Int8;
                a.opt_opd0_prec = TiuPrec::Int8;
                a.opt_opd1_prec = TiuPrec::Int8;
                a.opt_res0_sign = is_signed ? 1u : 0u;
                a.opt_opd0_sign = is_signed ? 1u : 0u;
                a.opt_opd1_sign = is_signed ? 1u : 0u;
                a.res0_n = 1;
                a.res0_c = static_cast<uint16_t>(tn);
                a.res0_h = 1;
                a.res0_w = static_cast<uint16_t>(tk);
                a.res0_addr = dst;
                a.opd0_addr = src0;
                a.opd1_addr = src1;
                st.emit_ar(a);
            };
            emit_i8_imm(ArEuType::And, t1, u8_q_lmem, 7u);
            emit_i8_imm(ArEuType::Max, t2, t1, 4u);
            emit_i8_imm(ArEuType::Sub, t2, t2, 4u);
            emit_i8_bin(ArEuType::Add, t1, t1, t2);
            emit_i8_imm(ArEuType::Max, t2, t1, 8u);
            emit_i8_imm(ArEuType::Sub, t2, t2, 8u);
            emit_i8_bin(ArEuType::Add, t1, t1, t2);
            emit_i8_imm(ArEuType::LogicShift, t2, u8_q_lmem, static_cast<uint8_t>(-3), false, true);
            emit_i8_imm(ArEuType::Sub, t2, t2, 1u, true);
            emit_i8_bin(ArEuType::Xor, t1, t1, t2, false);
            emit_i8_bin(ArEuType::Sub, u8_q_lmem, t2, t1, true);

            // Signed INT8 [1, tn, 1, tk] -> BF16 [1, tn, 1, tk]
            {
                ArDesc c;
                c.tsk_eu_typ = ArEuType::Cast;
                c.tsk_opd_num = 1;
                c.opt_res0_prec = TiuPrec::Bf16;
                c.opt_opd0_prec = TiuPrec::Int8;
                c.opt_res0_sign = 1;
                c.opt_opd0_sign = 1;
                c.res0_n = 1;
                c.res0_c = static_cast<uint16_t>(tn);
                c.res0_h = 1;
                c.res0_w = static_cast<uint16_t>(tk);
                c.res0_addr = dq_lmem;
                c.opd0_addr = u8_q_lmem;
                st.emit_ar(c);
            }

            // Broadcast-multiply BF16 [1, tn, tk/16, 16] *= compact BF16 scales [1, tn, tk/16, 1]
            {
                const uint32_t ng = tk / 16u;
                ArDesc m;
                m.tsk_eu_typ = ArEuType::Mul;
                m.tsk_opd_num = 2;
                m.opt_res0_prec = TiuPrec::Bf16;
                m.opt_opd0_prec = TiuPrec::Bf16;
                m.opt_opd1_prec = TiuPrec::Bf16;
                m.opt_res0_sign = 1;
                m.opt_opd0_sign = 1;
                m.opt_opd1_sign = 1;
                m.short_res0_str = ShortStride::UserStride;
                m.short_opd0_str = ShortStride::UserStride;
                m.short_opd1_str = ShortStride::UserStride;
                m.res0_n = 1;
                m.res0_c = static_cast<uint16_t>(tn);
                m.res0_h = static_cast<uint16_t>(ng);
                m.res0_w = 16u;
                m.res0_c_str = tk;
                m.res0_h_str = 16u;
                m.res0_w_str = 1u;
                m.opd0_c_str = tk;
                m.opd0_h_str = 16u;
                m.opd0_w_str = 1u;
                m.opd1_c_str = scale_preexpanded ? (2u * ng) : ng;
                m.opd1_h_str = scale_preexpanded ? 2u : 1u;
                m.opd1_w_str = 0u;
                m.res0_addr = dq_lmem;
                m.opd0_addr = dq_lmem;
                m.opd1_addr = scale_preexpanded ? (q_lmem + 2u) : q_lmem;
                st.emit_ar(m);
            }
            return;
        }
        if (is_mxfp4_weight(weight_bits, sym_zp_bf16)) {
            assert(group_size == 32u && (tk % 32u) == 0);
            // Verbatim GGUF block_mxfp4 nibbles: 16 bytes -> 32 weights per group
            // (low nibbles = [0..15], high nibbles = [16..31]).
            const uint32_t s0_cstr = u8_eu_stride(tk / 2u);
            emit_u8_const_strided(ArEuType::And, tk / 32u, 16u,
                                  u8_q_lmem, tk, 32u,
                                  w_lo_lmem, s0_cstr, 16u, 0x0fu, false);
            emit_u8_const_strided(ArEuType::LogicShift, tk / 32u, 16u,
                                  u8_q_lmem + 16u, tk, 32u,
                                  w_lo_lmem, s0_cstr, 16u, static_cast<uint8_t>(-4), true);

            // Decode FP4 E2M1 nibble u in [0..15] -> q = 12 + kvalues_mxfp4[u] in [0..24]
            // using two UINT8 [1, tn, 1, tk] temps aliased inside BF16 dq_lmem.
            const uint32_t t1 = dq_lmem;
            const uint32_t t2 = dq_lmem + div_up(tn, kNpuNum) * u8_eu_stride(tk);
            auto emit_u8_imm = [&](ArEuType op, uint32_t dst, uint32_t src0, uint8_t imm,
                                   bool is_signed = false, bool opd1_signed = false) {
                ArDesc a;
                a.tsk_eu_typ = op;
                a.tsk_opd_num = 2;
                a.opt_opd1_const = 1;
                a.opt_res0_prec = TiuPrec::Int8;
                a.opt_opd0_prec = TiuPrec::Int8;
                a.opt_opd1_prec = TiuPrec::Int8;
                a.opt_res0_sign = is_signed ? 1u : 0u;
                a.opt_opd0_sign = is_signed ? 1u : 0u;
                a.opt_opd1_sign = (is_signed || opd1_signed) ? 1u : 0u;
                if (op == ArEuType::LogicShift) a.opd2_n_str = 3u;
                a.res0_n = 1;
                a.res0_c = static_cast<uint16_t>(tn);
                a.res0_h = 1;
                a.res0_w = static_cast<uint16_t>(tk);
                a.res0_addr = dst;
                a.opd0_addr = src0;
                a.opd1_addr = imm;
                st.emit_ar(a);
            };
            auto emit_u8_bin = [&](ArEuType op, uint32_t dst, uint32_t src0, uint32_t src1) {
                ArDesc a;
                a.tsk_eu_typ = op;
                a.tsk_opd_num = 2;
                a.opt_res0_prec = TiuPrec::Int8;
                a.opt_opd0_prec = TiuPrec::Int8;
                a.opt_opd1_prec = TiuPrec::Int8;
                a.opt_res0_sign = 0;
                a.opt_opd0_sign = 0;
                a.opt_opd1_sign = 0;
                a.res0_n = 1;
                a.res0_c = static_cast<uint16_t>(tn);
                a.res0_h = 1;
                a.res0_w = static_cast<uint16_t>(tk);
                a.res0_addr = dst;
                a.opd0_addr = src0;
                a.opd1_addr = src1;
                st.emit_ar(a);
            };

            // mag = {0,1,2,3,4,6,8,12} from m = u & 7
            emit_u8_imm(ArEuType::And, t1, u8_q_lmem, 7u);
            emit_u8_imm(ArEuType::Max, t2, t1, 4u);
            emit_u8_imm(ArEuType::Sub, t2, t2, 4u);
            emit_u8_bin(ArEuType::Add, t1, t1, t2);        // {0,1,2,3,4,6,8,10}
            emit_u8_imm(ArEuType::Max, t2, t1, 8u);
            emit_u8_imm(ArEuType::Sub, t2, t2, 8u);        // {0,0,0,0,0,0,0,2}
            emit_u8_bin(ArEuType::Add, t1, t1, t2);        // mag: {0,1,2,3,4,6,8,12}

            // sign mask: 0x00 if u<8 (positive), 0xFF if u>=8 (negative)
            emit_u8_imm(ArEuType::LogicShift, t2, u8_q_lmem, static_cast<uint8_t>(-3), false, true);
            emit_u8_imm(ArEuType::Sub, t2, t2, 1u, true);  // INT8: 0->-1(0xFF), 1->0(0x00)
            emit_u8_imm(ArEuType::Xor, t2, t2, 0xffu);     // 0x00 if pos, 0xFF if neg

            // q = (12 + mag) - ((2 * mag) & sign_mask) in [0..24]
            emit_u8_imm(ArEuType::Add, u8_q_lmem, t1, 12u);
            emit_u8_bin(ArEuType::Add, t1, t1, t1);
            emit_u8_bin(ArEuType::And, t1, t1, t2);
            emit_u8_bin(ArEuType::Sub, u8_q_lmem, u8_q_lmem, t1);

            if (!scale_preexpanded) {
                emit_expand_sym_scale_2b_lmem(st, tn, tk / group_size, sym_zp_bf16, q_lmem, dq_lmem);
            }
            st.emit_rq_dq(make_dq2_op(tn, tk, group_size, /*weight_bits=*/8u,
                                      /*weight_signed=*/false, u8_q_lmem, q_lmem, dq_lmem));
            return;
        }
        if (sym_zp_bf16 != 0 && !scale_preexpanded) {
            emit_expand_sym_scale_2b_lmem(st, tn, tk / group_size, sym_zp_bf16, q_lmem, dq_lmem);
        }
        st.emit_rq_dq(make_dq2_op(tn, tk, group_size, weight_bits, weight_signed,
                                  w_lo_lmem, q_lmem, dq_lmem));
        return;
    }

    const bool is_w5_blk32 = (weight_bits == 5u && w5_layout == W5Layout::Block32);
    assert(is_w5_blk32 ? ((tk % 32u) == 0) : ((tk % 128u) == 0));
    const uint32_t u8_h_lmem = dq_lmem;
    const uint32_t u8_cstr = u8_eu_stride(tk);

    const uint32_t lo_width = is_w5_blk32 ? 16u : (weight_bits == 5u ? 32u : 64u);
    const uint32_t lo_h = tk / (lo_width * 2u);
    const uint32_t lo_cstr = u8_eu_stride(tk / 2u);
    // Low nibbles retain GGUF's interleave (16B for Block32 Q5_0/Q5_1, 32B for Q5_K, 64B for Q6_K).
    emit_u8_const_strided(ArEuType::And, lo_h, lo_width,
                          u8_q_lmem, u8_cstr, lo_width * 2u,
                          w_lo_lmem, lo_cstr, lo_width, 0x0fu, false);
    emit_u8_const_strided(ArEuType::LogicShift, lo_h, lo_width,
                          u8_q_lmem + lo_width, u8_cstr, lo_width * 2u,
                          w_lo_lmem, lo_cstr, lo_width, static_cast<uint8_t>(-4), true);

    // Write each high slice straight to its final position. All slices use
    // the same mask after shifting, so one contiguous pass removes stray bits
    // instead of serializing a temporary copy and an AND per slice.
    const uint8_t mask = weight_bits == 5u ? 0x10u : 0x30u;
    const uint32_t hi_cstr = u8_eu_stride(plane1_k_bytes_for(tk, weight_bits));
    if (is_w5_blk32) {
        // W5Layout::Block32 (K % 128 != 0, K % 32 == 0, e.g. K=704): 4B transposed hi plane per 32 elems.
        // Byte wh[j] (j=0..3) bit k (k=0..7) holds the 5th bit of element (k*4 + j).
        const uint32_t nb32 = tk / 32u;
        for (uint32_t k = 0; k < 8u; ++k) {
            const int sh = 4 - static_cast<int>(k);
            emit_u8_const_strided(sh ? ArEuType::LogicShift : ArEuType::And, nb32, 4u,
                                  u8_h_lmem + k * 4u, u8_cstr, 32u,
                                  w_hi_lmem, hi_cstr, 4u,
                                  sh ? static_cast<uint8_t>(sh) : mask, sh != 0);
        }
    } else if (weight_bits == 5u && w5_layout == W5Layout::Half128) {
        // Sub-superblock W5-g32 layout (K % 256 == 128): 16B nibble-packed high plane per 128 elems
        // (low nibble = groups 0..3 for l=0..15; high nibble = groups 0..3 for l=16..31).
        const uint32_t nh = tk / 128u;
        for (uint32_t g = 0; g < 4u; ++g) {
            const int sh_lo = 4 - static_cast<int>(g);
            emit_u8_const_strided(ArEuType::LogicShift, nh, 16u,
                                  u8_h_lmem + g * 32u, u8_cstr, 128u,
                                  w_hi_lmem, hi_cstr, 16u,
                                  static_cast<uint8_t>(sh_lo), true);
            const int sh_hi = -static_cast<int>(g);
            emit_u8_const_strided(sh_hi ? ArEuType::LogicShift : ArEuType::And, nh, 16u,
                                  u8_h_lmem + g * 32u + 16u, u8_cstr, 128u,
                                  w_hi_lmem, hi_cstr, 16u,
                                  sh_hi ? static_cast<uint8_t>(sh_hi) : mask, sh_hi != 0);
        }
    } else {
        assert(weight_bits == 6u || (tk % 256u) == 0);
        const uint32_t hi_bits = weight_bits - 4u;
        const uint32_t slices = 8u / hi_bits;
        const uint32_t block = 32u * slices;
        for (uint32_t b = 0; b < slices; ++b) {
            const int sh = 4 - static_cast<int>(b * hi_bits);
            emit_u8_const_strided(sh ? ArEuType::LogicShift : ArEuType::And, tk / block, 32u,
                                  u8_h_lmem + b * 32u, u8_cstr, block,
                                  w_hi_lmem, hi_cstr, 32u,
                                  sh ? static_cast<uint8_t>(sh) : mask, sh != 0);
        }
    }
    emit_u8_const_strided(ArEuType::And, 1u, tk, u8_h_lmem, u8_cstr, tk,
                          u8_h_lmem, u8_cstr, tk, mask, false);

    // Merge high and low planes. Reuse U8_H storage only after this OR.
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Or;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Int8;
        a.opt_opd0_prec = TiuPrec::Int8;
        a.opt_opd1_prec = TiuPrec::Int8;
        a.opt_res0_sign = 0;
        a.opt_opd0_sign = 0;
        a.opt_opd1_sign = 0;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = 1;
        a.res0_w = static_cast<uint16_t>(tk);
        a.res0_addr = u8_q_lmem;
        a.opd0_addr = u8_q_lmem;
        a.opd1_addr = u8_h_lmem;
        st.emit_ar(a);
    }
    if (weight_bits == 5u) {
        if (sym_zp_bf16 != 0 && !scale_preexpanded) {
            emit_expand_sym_scale_2b_lmem(st, tn, tk / group_size, sym_zp_bf16, q_lmem, dq_lmem);
        }
        st.emit_rq_dq(make_dq2_op(tn, tk, group_size, /*weight_bits=*/8u,
                                  /*weight_signed=*/false, u8_q_lmem, q_lmem, dq_lmem));
        return;
    }

    // 4. Signed offset: U8_Q = INT8(U8_Q) - 32 -> [-32..+31]
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Sub;
        a.tsk_opd_num = 2;
        a.opt_opd1_const = 1;
        a.opt_res0_prec = TiuPrec::Int8;
        a.opt_opd0_prec = TiuPrec::Int8;
        a.opt_opd1_prec = TiuPrec::Int8;
        a.opt_res0_sign = 1;
        a.opt_opd0_sign = 1;
        a.opt_opd1_sign = 1;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = 1;
        a.res0_w = static_cast<uint16_t>(tk);
        a.res0_addr = u8_q_lmem;
        a.opd0_addr = u8_q_lmem;
        a.opd1_addr = 32u;
        st.emit_ar(a);
    }

    // 5. Cast INT8 -> BF16 into dq_lmem
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Cast;
        a.tsk_opd_num = 1;
        a.opt_res0_prec = TiuPrec::Bf16;
        a.opt_opd0_prec = TiuPrec::Int8;
        a.opt_res0_sign = 1;
        a.opt_opd0_sign = 1;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = 1;
        a.res0_w = static_cast<uint16_t>(tk);
        a.res0_addr = dq_lmem;
        a.opd0_addr = u8_q_lmem;
        st.emit_ar(a);
    }

    // 6. Multiply by native g=16 BF16 scales [1, tn, tk/16, 1] broadcast along w=16 (1 BF16 EU)
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Mul;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Bf16;
        a.opt_opd0_prec = TiuPrec::Bf16;
        a.opt_opd1_prec = TiuPrec::Bf16;
        a.opt_res0_sign = 1;
        a.opt_opd0_sign = 1;
        a.opt_opd1_sign = 1;
        a.short_res0_str = ShortStride::UserStride;
        a.short_opd0_str = ShortStride::UserStride;
        a.short_opd1_str = ShortStride::UserStride;
        a.res0_n = 1;
        a.res0_c = static_cast<uint16_t>(tn);
        a.res0_h = static_cast<uint16_t>(tk / 16u);
        a.res0_w = 16u;
        a.res0_addr = dq_lmem;
        a.opd0_addr = dq_lmem;
        a.opd1_addr = q_lmem;
        a.res0_n_str = 0;
        a.res0_c_str = tk;
        a.res0_h_str = 16u;
        a.res0_w_str = 1u;
        a.opd0_n_str = 0;
        a.opd0_c_str = tk;
        a.opd0_h_str = 16u;
        a.opd0_w_str = 1u;
        a.opd1_n_str = 0;
        a.opd1_c_str = tk / 16u;
        a.opd1_h_str = 1u;
        a.opd1_w_str = 0u;
        st.emit_ar(a);
    }
}

} // namespace

Dq2MatMulTilingInfo plan_dq2_matmul_tiling(const Dq2MatMulConfig& cfg,
                                           uint32_t num_cores) {
    validate_config(cfg);
    if (!CoreTopology::is_supported_width(num_cores)) {
        throw std::invalid_argument("plan_dq2_matmul_tiling: unsupported num_cores");
    }

    Dq2MatMulTilingInfo info;
    partition_n_cores(cfg.N, num_cores, info.core_n_start, info.core_n_len);
    uint32_t max_core_n = *std::max_element(info.core_n_len, info.core_n_len + num_cores);
    info.use_decode_transpose_path =
        (cfg.M <= kNpuNum) && (cfg.force_tm == 0 || cfg.force_tm <= kNpuNum);

    // Choose candidate Tm values: full M (no M-splitting!) for small-batch decode M<=16; up to 512 for prefill
    std::vector<uint32_t> tm_candidates;
    if (cfg.force_tm > 0) {
        tm_candidates.push_back(std::min(cfg.force_tm, cfg.M));
    } else if (info.use_decode_transpose_path) {
        tm_candidates.push_back(cfg.M);
    } else {
        for (uint32_t c : {512u, 256u, 128u, 64u, 32u, 16u, 8u, 1u}) {
            uint32_t v = std::min(cfg.M, c);
            if (v > 0 && std::find(tm_candidates.begin(), tm_candidates.end(), v) == tm_candidates.end()) {
                tm_candidates.push_back(v);
            }
        }
    }

    // Candidate Tk values: prefer full K (single K-tile, zero K-reduction overhead!)
    const uint32_t tk_align = (cfg.weight_bits == 5u)
                                  ? (((cfg.K % 256u) == 0) ? 256u : (((cfg.K % 128u) == 0) ? 128u : 32u))
                                  : ((cfg.weight_bits == 6u)
                                         ? 128u
                                         : (is_nvfp4_weight(cfg.weight_bits, cfg.sym_zp_bf16, cfg.group_size)
                                                ? 32u
                                                : cfg.group_size));
    std::vector<uint32_t> tk_candidates;
    if (cfg.force_tk > 0) {
        if (cfg.force_tk % tk_align != 0) {
            throw std::invalid_argument("force_tk must be a multiple of group_size (and 128/256 for W5/W6)");
        }
        tk_candidates.push_back(std::min(cfg.force_tk, cfg.K));
    } else {
        tk_candidates.push_back(cfg.K);
        for (uint32_t cand : {4096u, 3072u, 2048u, 1024u, 512u, 256u, 128u}) {
            if (cand < cfg.K && (cand % tk_align) == 0) {
                tk_candidates.push_back(cand);
            }
        }
        if (tk_candidates.back() > tk_align) {
            tk_candidates.push_back(tk_align);
        }
    }

    // Candidate Tn values: balance large contiguous DDR bursts with low pipeline fill/drain bubbles.
    // For M==1 decode, allow larger Tn (up to 320) so huge matrices like lm_head (62080/core)
    // issue 2.5x fewer tiles/GDMA descriptors and smaller CMD buffers!
    std::vector<uint32_t> tn_candidates;
    if (cfg.force_tn > 0) {
        tn_candidates.push_back(std::min(cfg.force_tn, max_core_n));
    } else {
        uint32_t tn_cap = (cfg.M <= 16u) ? 320u : 128u;
        uint32_t target_tiles = (cfg.M <= 16u) ? 8u : ((max_core_n >= 1024) ? 8u : 4u);
        uint32_t ideal_tn = align_up(div_up(max_core_n, target_tiles), kNpuNum);
        ideal_tn = std::max<uint32_t>(kNpuNum, std::min(ideal_tn, tn_cap));

        // With short K and enough rows to fill the lanes, the four-tile
        // policy spends too much time restarting the down projection. Prefer
        // a wider output stripe if the *same* (tm, tk) fits. This changes
        // neither the order of K reduction nor the forced-tiling contract.
        if (cfg.M > kNpuNum && cfg.K <= 1024u && max_core_n >= 256u) {
            const uint32_t stripe = cfg.M < 32u ? 192u : (cfg.K <= 512u ? 256u : 160u);
            tn_candidates.push_back(stripe);
        }

        for (uint32_t t = std::min(tn_cap, align_up(max_core_n, kNpuNum)); t >= kNpuNum; t -= kNpuNum) {
            uint32_t eff_t = std::min(t, max_core_n);
            if (eff_t <= ideal_tn && (max_core_n % eff_t) == 0) {
                tn_candidates.push_back(eff_t);
            }
        }
        for (uint32_t t = std::min(tn_cap, align_up(max_core_n, kNpuNum)); t >= kNpuNum; t -= kNpuNum) {
            uint32_t eff_t = std::min(t, max_core_n);
            if (std::find(tn_candidates.begin(), tn_candidates.end(), eff_t) == tn_candidates.end()) {
                tn_candidates.push_back(eff_t);
            }
        }
        if (tn_candidates.empty()) {
            tn_candidates.push_back(std::max<uint32_t>(1u, max_core_n));
        }
    }

    // Lock in the normal M/K schedule first. Including the overlap in the
    // search could turn a rounded multi-K reduction into a single MM when
    // a batch is split into shorter per-sequence panels.
    auto widen_split = [&](Dq2MatMulTilingInfo t) {
        const bool full_decode = t.use_decode_transpose_path && t.tk == cfg.K && t.tn <= 128;
        const bool narrow_prefill = t.use_k_outer_resident_y && t.tm > 256 && t.tn <= 32;
        if (num_cores != 4 || cfg.weight_per_core_sliced || cfg.force_tn || cfg.force_tm || cfg.force_tk ||
            t.preload_all_scale_zp ||
            !is_split_plane_bits(cfg.weight_bits) || cfg.sym_zp_bf16 || cfg.K <= 4096 ||
            max_core_n < 1024 || (!full_decode && !narrow_prefill)) return t;
        // Keep enough stripes to cover the pipeline fill and drain.
        const uint32_t tn = t.tn + kNpuNum;
        if (tn * 8 > max_core_n) return t;
        const auto plan = layout_lmem(t.tm, t.tk, tn, max_core_n, cfg.K, cfg.group_size, cfg.weight_bits,
                                      t.use_decode_transpose_path, false, t.use_k_outer_resident_y, true,
                                      cfg.sym_zp_bf16);
        if (plan.total_bytes <= kLaneSize) {
            t.tn = tn;
            t.reuse_split_low = true;
            t.peak_lmem_bytes_per_lane = plan.total_bytes;
        }
        return t;
    };

    // Search for the best fitting (tm, tk, tn, preload_all_q) within kLaneSize (256 KiB):
    // 1. Find best standard (single-K preferred, then standard multi-K) tiling.
    const uint32_t min_tn_pref = (cfg.force_tn > 0) ? 1u : std::min<uint32_t>(32u, max_core_n);
    bool found_std = false;
    Dq2MatMulTilingInfo best_std = info;

    for (uint32_t min_tn : {min_tn_pref, 1u}) {
        if (found_std) break;
        for (uint32_t tk : tk_candidates) {
            if (found_std) break;
            for (uint32_t cur_tm : tm_candidates) {
                if (found_std) break;
                for (uint32_t tn : tn_candidates) {
                    if (tn < min_tn) continue;
                    // Expansion borrows the first dequantized tile before it
                    // is live. Keep the per-tile path if its scratch or the
                    // descriptor's row count can't fit the full scale slab.
                    const uint64_t scales = uint64_t(div_up(max_core_n, kNpuNum)) * (cfg.K / cfg.group_size) * 4u;
                    const uint64_t scratch = uint64_t(div_up(tn, kNpuNum)) * bf16_eu_stride(tk) * 2u;
                    const bool can_preload_q =
                        (!cfg.sym_zp_bf16 || (max_core_n <= UINT16_MAX && scales <= scratch)) &&
                        (tk == cfg.K) && (cur_tm == cfg.M) &&
                        ((tn % kNpuNum) == 0 || tn >= max_core_n) &&
                        scales <= 48u * 1024u;

                    for (bool preload_q : {can_preload_q, false}) {
                        if (preload_q && !can_preload_q) continue;
                        LmemPlan plan = layout_lmem(cur_tm, tk, tn, max_core_n, cfg.K,
                                                    cfg.group_size, cfg.weight_bits,
                                                    info.use_decode_transpose_path, preload_q, false, false,
                                                    cfg.sym_zp_bf16);
                        if (plan.total_bytes <= kLaneSize) {
                            best_std.tm = cur_tm;
                            best_std.tk = tk;
                            best_std.tn = tn;
                            best_std.preload_all_scale_zp = preload_q;
                            best_std.use_k_outer_resident_y = false;
                            best_std.peak_lmem_bytes_per_lane = plan.total_bytes;
                            found_std = true;
                            break;
                        }
                    }
                    if (found_std) break;
                }
            }
        }
    }

    // 2. Generic K-Outer Resident-Y Multi-K Tiling (for Prefill M > 1 when single-K cannot hold all M rows):
    //    Keeps Y[tm, n_len] resident in LMEM and loads X[tm, tk] ONCE per K-tile instead of per N-tile,
    //    reducing full weight passes from 4x-8x down to 1x (e.g., down_proj K=9216, M=512 -> tm=512, tk=2304)!
    if (cfg.allow_k_outer_resident_y && !info.use_decode_transpose_path && cfg.force_tk == 0 &&
        (!found_std || best_std.tk < cfg.K || div_up(cfg.M, best_std.tm) > 1u)) {
        // Grouping independent requests can make a previously single-K
        // projection spill. K-outer adds rounded partial results, so that
        // change alone can alter the next token of an existing request.
        // Pin the serial reduction. Independent rows can share a larger
        // resident-Y panel when that eliminates complete weight passes.
        Dq2MatMulTilingInfo serial;
        if (cfg.rows_per_sequence && cfg.rows_per_sequence < cfg.M &&
            cfg.M % cfg.rows_per_sequence == 0 && !cfg.force_tm && !cfg.force_tn) {
            auto single = cfg;
            single.M = cfg.rows_per_sequence;
            single.rows_per_sequence = 0;
            const auto ref = plan_dq2_matmul_tiling(single, num_cores);
            if (ref.tk == cfg.K && found_std && best_std.tk == cfg.K) return best_std;
            if (ref.tk != cfg.K && !ref.use_decode_transpose_path) {
                if (!ref.use_k_outer_resident_y || num_cores != 4 || cfg.weight_per_core_sliced ||
                    cfg.M < 256 || max_core_n < 1024 || ref.tk < 4096 || ref.tm >= 128) return ref;
                serial = ref;
            }
        }
        std::vector<uint32_t> kouter_tks;
        for (uint32_t d : {2u, 3u, 4u, 6u, 8u}) {
            if (cfg.K % d == 0) {
                uint32_t cand = cfg.K / d;
                if (cand >= tk_align && (cand % tk_align) == 0 &&
                    std::find(kouter_tks.begin(), kouter_tks.end(), cand) == kouter_tks.end()) {
                    kouter_tks.push_back(cand);
                }
            }
        }
        for (uint32_t cand : {4096u, 3072u, 2304u, 2048u, 1536u, 1024u, 512u, 256u, 128u}) {
            if (cand < cfg.K && (cand % tk_align) == 0 &&
                std::find(kouter_tks.begin(), kouter_tks.end(), cand) == kouter_tks.end()) {
                kouter_tks.push_back(cand);
            }
        }
        std::sort(kouter_tks.begin(), kouter_tks.end(), std::greater<uint32_t>());
        if (serial.tk) kouter_tks.assign(1, serial.tk);

        uint32_t std_passes = found_std ? div_up(cfg.M, best_std.tm) : UINT32_MAX;
        bool std_is_multi_k = found_std && (best_std.tk < cfg.K);

        for (uint32_t cur_tm : tm_candidates) {
            uint32_t passes = div_up(cfg.M, cur_tm);
            if (serial.tk && passes >= div_up(cfg.M, serial.tm)) return serial;
            if (found_std && !std_is_multi_k && passes >= std_passes) continue;
            if (found_std && std_is_multi_k && passes > std_passes) continue;
            for (uint32_t tk : kouter_tks) {
                for (uint32_t tn : tn_candidates) {
                    if (tn < min_tn_pref) continue;
                    LmemPlan plan = layout_lmem(cur_tm, tk, tn, max_core_n, cfg.K,
                                                cfg.group_size, cfg.weight_bits,
                                                /*decode_path=*/false, /*preload_all_q=*/false,
                                                /*k_outer_resident_y=*/true, /*reuse_split_low=*/false,
                                                cfg.sym_zp_bf16);
                    if (plan.total_bytes <= kLaneSize) {
                        info.tm = cur_tm;
                        info.tk = tk;
                        info.tn = tn;
                        info.preload_all_scale_zp = false;
                        info.use_k_outer_resident_y = true;
                        info.peak_lmem_bytes_per_lane = plan.total_bytes;
                        return widen_split(info);
                    }
                }
            }
        }
        if (serial.tk) return serial;
    }

    if (found_std) {
        // Widen independent output stripes only after choosing the reduction
        // order. Inserting these into tn_candidates would also change the
        // resident-Y search, possibly introducing a different K partition.
        // Short row panels have more room to amortize DMA setup. Keep at
        // least two stripes per full core for the load/compute pipeline.
        // On narrower topologies or short tails the extra stripe latency
        // offsets the savings in descriptors. Keep their original schedule.
        if (num_cores == 4u && !cfg.force_tn && !cfg.force_tk && !cfg.force_tm &&
            cfg.M > kNpuNum && best_std.tk == cfg.K && max_core_n >= 1536u && cfg.K <= 4096u) {
            const uint32_t budget = cfg.M <= 96u
                                        ? (is_split_plane_bits(cfg.weight_bits) ? 768u : 1024u)
                                        : 384u;
            const uint32_t cap = std::min({max_core_n / 2u, 768u, budget * 1024u / cfg.K});
            for (uint32_t tn = (cap / 32u) * 32u; tn > best_std.tn; tn -= 32u) {
                auto plan = layout_lmem(best_std.tm, cfg.K, tn, max_core_n, cfg.K, cfg.group_size,
                                        cfg.weight_bits, false, best_std.preload_all_scale_zp, false, false,
                                        cfg.sym_zp_bf16);
                if (plan.total_bytes <= kLaneSize) {
                    best_std.tn = tn;
                    best_std.peak_lmem_bytes_per_lane = plan.total_bytes;
                    break;
                }
            }
        }
        return widen_split(best_std);
    }

    throw std::runtime_error("Failed to find valid LMEM tiling for Dq2MatMulConfig (" +
                             std::to_string(cfg.M) + "x" + std::to_string(cfg.K) + "x" +
                             std::to_string(cfg.N) + ")");
}

namespace {

// The output is produced in parallel N stripes. Pack the four stores of
// each stripe into the now dead normalization buffer, so the two ranks
// can exchange contiguous BF16 values without a second matmul or K split.
// All four GDMA streams issue the same number of equal-width stripes.
struct ProjectionExchange {
    struct StripeSpec {
        uint32_t m_off = 0;
        uint32_t tm = 0;
        uint32_t n_start = 0;      // First column in [0, n_per_core)
        uint32_t cols = 0;         // Total columns across sub-tiles in this stripe
        uint32_t elems = 0;        // tm * cols (per core)
        uint32_t first_tile = 0;   // First N-tile index in [0, num_n_tiles)
        uint32_t tile_count = 0;   // Number of coalesced N-tiles in this stripe
        uint64_t packed_off = 0;   // Byte offset from `scratch`
    };

    MultiCoreCmdBuffer& cmd;
    const Dq2MatMulConfig& cfg;
    uint64_t scratch;
    uint32_t sequence;
    uint32_t core;
    uint32_t tn;
    uint32_t n_per_core;
    const std::vector<StripeSpec>& stripes;

    uint64_t packed_addr(uint32_t s) const {
        return make_tagged_addr(cfg.tag_output, scratch + stripes[s].packed_off);
    }

    uint64_t l2_addr(uint32_t s) const {
        return kL2SramBaseAddr + (s & 1u) * (kL2SramSizeBytes / 2u);
    }

    // Stage one sub-tile (t_idx in [first_tile, first_tile + tile_count)) of stripe s
    // into core's contiguous slice of p.packed and p.l2.
    void stage_subtile(uint32_t s, uint32_t t_idx, uint32_t local) const {
        auto& st = cmd.core(core);
        const auto& sp = stripes[s];
        const uint32_t local_n_off = t_idx * tn;
        const uint32_t cols = std::min(tn, n_per_core - local_n_off);
        const uint32_t tile_elems = sp.tm * cols;
        const uint64_t core_base = static_cast<uint64_t>(core) * sp.elems * 2u;
        const uint64_t sub_off = static_cast<uint64_t>(local_n_off - sp.n_start) * sp.tm * 2u;

        auto store = make_l2s_y(sp.tm, cols, cols, local, cfg.tag_output, 0, 0, 0);
        store.dst_addr = packed_addr(s) + core_base + sub_off;
        st.emit_dma_tensor(store);
        DmaGeneralDesc copy;
        copy.src_addr = store.dst_addr;
        copy.dst_addr = l2_addr(s) + core_base + sub_off;
        copy.src_wsize = tile_elems;
        st.emit_dma_general(copy);
    }

    void drain(uint32_t s) const {
        auto& st = cmd.core(core);
        const auto& sp = stripes[s];
        const uint64_t core_base = static_cast<uint64_t>(core) * sp.elems * 2u;
        const uint64_t p_addr = packed_addr(s) + core_base;
        DmaGeneralDesc copy;
        copy.src_addr = l2_addr(s) + core_base;
        copy.dst_addr = p_addr;
        copy.src_wsize = sp.elems;
        st.emit_dma_general(copy);
        // DMA_general addresses L2, DMA_tensor restores the DDR stride per sub-tile.
        for (uint32_t i = 0; i < sp.tile_count; ++i) {
            const uint32_t t_idx = sp.first_tile + i;
            const uint32_t local_n_off = t_idx * tn;
            const uint32_t cols = std::min(tn, n_per_core - local_n_off);
            const uint64_t sub_off = static_cast<uint64_t>(local_n_off - sp.n_start) * sp.tm * 2u;
            auto unpack = make_l2s_y(sp.tm, cols, cfg.N, 0, cfg.tag_output, cfg.offset_output,
                                     sp.m_off, core * n_per_core + local_n_off);
            unpack.src_addr = p_addr + sub_off;
            unpack.src_nstride = unpack.src_hstride = 1;
            unpack.src_cstride = cols;
            st.emit_dma_tensor(unpack, PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
        }
    }

    uint8_t handshake(uint32_t s) const {
        return static_cast<uint8_t>(kC2cCdmaSyncBase + 2u * ((sequence + s) & 1u));
    }

    void rendezvous(uint32_t s) const {
        auto& st = cmd.core(core);
        if (s && core == kCoreNum - 1u) st.emit_gdma_msg_sync(handshake(s - 1u) + 1u, 2u);
        st.emit_gdma_msg_sync(kC2cGdmaBarrierBase + (s & 1u), kCoreNum);
    }

    // Confirm stripe s is staged (and s-1 arrived), then launch CDMA for stripe s.
    void kick_cdma(uint32_t s) const {
        rendezvous(s);
        if (core == kCoreNum - 1u) {
            const auto& sp = stripes[s];
            auto& cdma = cmd.cdma();
            const auto sync = [&](uint8_t id) {
                cdma.emit_nop();
                cdma.emit_tx_send_msg(id, 2u);
                cdma.emit_tx_wait_msg(id, 2u);
                cdma.emit_nop();
            };
            cmd.core(core).emit_gdma_msg_sync(handshake(s), 2u);
            sync(handshake(s));
            CdmaSendDesc send;
            send.n_elems = sp.elems * kCoreNum;
            send.src_addr = packed_addr(s);
            cdma.emit_send(send);
            CdmaRecvDesc recv;
            recv.n_elems = send.n_elems;
            recv.dst_addr = l2_addr(s);
            cdma.emit_recv(recv);
            sync(handshake(s) + 1u);
        }
    }

    // Guard L2 slice boundary change when stripe (next_s) reuses the L2 half
    // just freed by draining (drained_s) with a different per-core slice size.
    void guard_l2_resize(uint32_t drained_s, uint32_t next_s) const {
        if (next_s < stripes.size() && stripes[next_s].elems != stripes[drained_s].elems) {
            cmd.core(core).emit_msg_sync(0x18, 2u * kCoreNum);
        }
    }

    // Synchronous advance used by single_k (stages s, kicks CDMA s, drains s-1).
    void advance(uint32_t s) const {
        kick_cdma(s);
        if (s) drain(s - 1u);
        if (s + 1u == stripes.size()) {
            rendezvous(s + 1u);
            drain(s);
        } else if (s) {
            guard_l2_resize(s - 1u, s + 1u);
        }
    }
};

std::vector<ProjectionExchange::StripeSpec> build_exchange_stripes(
    uint32_t M, uint32_t tm_step, uint32_t n_per_core, uint32_t tn, uint32_t coalesce) {
    std::vector<ProjectionExchange::StripeSpec> out;
    const uint32_t num_n_tiles = div_up(n_per_core, tn);
    uint64_t packed_off = 0;
    for (uint32_t m_off = 0; m_off < M; m_off += tm_step) {
        const uint32_t tm = std::min(tm_step, M - m_off);
        for (uint32_t t0 = 0; t0 < num_n_tiles; t0 += coalesce) {
            const uint32_t cnt = std::min(coalesce, num_n_tiles - t0);
            const uint32_t n0 = t0 * tn;
            const uint32_t cols = std::min(cnt * tn, n_per_core - n0);
            const uint32_t elems = tm * cols;
            out.push_back({m_off, tm, n0, cols, elems, t0, cnt, packed_off});
            packed_off += static_cast<uint64_t>(elems) * kCoreNum * 2u;
        }
    }
    return out;
}

} // namespace

Dq2MatMulTilingInfo emit_dq2_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const Dq2MatMulConfig& cfg) {
    return emit_dq2_matmul_4core(cmd_buf, cfg, nullptr);
}

Dq2MatMulTilingInfo emit_dq2_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const Dq2MatMulConfig& cfg,
                                          C2cProjection* exchange) {
    const uint32_t num_cores = cmd_buf.num_cores();
    Dq2MatMulTilingInfo tiling = plan_dq2_matmul_tiling(cfg, num_cores);
    // When pipelining a multi-K projection over C2C (e.g. M=512, K=8704, N=5120),
    // a single full-M k-outer pass with >=3 K-tiles leaves only the short final K-tile
    // (<=25% of compute) to hide the entire C2C AllReduce. Splitting M in half (tm=M/2)
    // halves Y_all & X LMEM so tk doubles (4 K-tiles -> 2 K-tiles, 50% compute on last K!),
    // keeps X read at 1x, and overlaps M-pass 0's C2C tail completely with M-pass 1!
    if (exchange && num_cores == kCoreNum && cmd_buf.core_start() == 0 &&
        !cfg.force_tm && !cfg.force_tk && !cfg.force_tn && !cfg.rows_per_sequence &&
        tiling.use_k_outer_resident_y && tiling.tm == cfg.M && cfg.M >= 512u &&
        div_up(cfg.K, tiling.tk) >= 3u &&
        uint64_t(cfg.M) * cfg.N * 2u >= 4ull * kL2SramSizeBytes) {
        Dq2MatMulConfig half_cfg = cfg;
        half_cfg.force_tm = cfg.M / 2u;
        const auto half_t = plan_dq2_matmul_tiling(half_cfg, num_cores);
        if (half_t.use_k_outer_resident_y && div_up(cfg.K, half_t.tk) <= 2u &&
            uint64_t(half_t.tn) * half_t.tm * kCoreNum * 2u <= kL2SramSizeBytes / 2u) {
            tiling = half_t;
        }
    }
    uint32_t max_core_n = *std::max_element(tiling.core_n_len, tiling.core_n_len + num_cores);
    LmemPlan lmem = layout_lmem(tiling.tm, tiling.tk, tiling.tn, max_core_n, cfg.K,
                                cfg.group_size, cfg.weight_bits,
                                tiling.use_decode_transpose_path,
                                tiling.preload_all_scale_zp,
                                tiling.use_k_outer_resident_y, tiling.reuse_split_low,
                                cfg.sym_zp_bf16);
    assert(lmem.total_bytes <= kLaneSize);

    const uint32_t K_p0 = plane0_k_bytes_for(cfg.K, cfg.weight_bits);
    const uint32_t K_p1 = plane1_k_bytes_for(cfg.K, cfg.weight_bits);
    const uint64_t plane1_base_off = cfg.offset_weight_hi
                                         ? cfg.offset_weight_hi
                                         : (cfg.offset_weight + static_cast<uint64_t>(cfg.N) * K_p0);
    const uint32_t ng_total = cfg.K / cfg.group_size;
    const bool single_k = (tiling.tk == cfg.K);
    const uint32_t out_n_stride = (cfg.out_n_stride > 0) ? cfg.out_n_stride : cfg.N;

    // All four cores must stage the same stripes. Single-K and multi-K both
    // support multi-M (tm <= M) with disjoint packed scratch per M-tile and
    // coalesced half-L2 stripes.
    const uint64_t min_output = (cfg.rows_per_sequence ? 2ull : 4ull) * kL2SramSizeBytes;
    const uint32_t m_tiles_total = div_up(cfg.M, tiling.tm);
    const uint32_t n_tiles_total = div_up(max_core_n, tiling.tn);
    const uint64_t tile_bytes_all = uint64_t(tiling.tn) * tiling.tm * kCoreNum * 2u;
    const bool path_ok = !tiling.use_decode_transpose_path;
    const bool reduce = exchange && num_cores == kCoreNum && cmd_buf.core_start() == 0 &&
                        path_ok &&
                        uint64_t(cfg.M) * cfg.N * 2u >= min_output &&
                        m_tiles_total * (max_core_n / tiling.tn) >= 8u &&
                        tile_bytes_all > 0 && tile_bytes_all <= kL2SramSizeBytes / 2u &&
                        max_core_n * kCoreNum == cfg.N && !cfg.out_n_offset && !cfg.out_n_stride;

    // Coalesce narrow tiles into larger L2 stripes to slash CDMA/barrier counts
    // while keeping >= 8 stripes to hide tail latency.
    uint32_t exchange_coalesce = 1u;
    std::vector<ProjectionExchange::StripeSpec> exchange_stripes;
    if (reduce) {
        const uint32_t max_fit = static_cast<uint32_t>((kL2SramSizeBytes / 2u) / tile_bytes_all);
        if (single_k && m_tiles_total == 1u) {
            // C2C-bound single-K (e.g. o_proj/ssm_out): coalesce only very narrow
            // stripes (<= 128 KiB -> 256 KiB) so first-stripe latency stays minimal.
            if (tile_bytes_all <= kL2SramSizeBytes / 8u && max_fit >= 2u && n_tiles_total >= 16u) {
                exchange_coalesce = 2u;
            }
        } else {
            // Multi-K or multi-M (e.g. M=512/M=256 ffn_down): coalesce up to
            // half-L2 (512 KiB) while keeping >= 10 stripes across all M-passes!
            uint32_t c = std::min(max_fit, std::max(1u, (m_tiles_total * n_tiles_total) / 10u));
            while (c > 1u && (n_tiles_total % c) != 0) --c;
            exchange_coalesce = std::max(1u, c);
        }
        exchange_stripes = build_exchange_stripes(cfg.M, tiling.tm, max_core_n, tiling.tn, exchange_coalesce);
    }
    if (exchange) exchange->emitted = reduce;
    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);
        const uint32_t n_base = tiling.core_n_start[c];
        const uint32_t n_len = tiling.core_n_len[c];
        if (n_len == 0) continue;
        const ProjectionExchange stripe{cmd_buf, cfg, reduce ? exchange->scratch : 0,
                                        reduce ? exchange->sequence : 0, c, tiling.tn, n_len,
                                        exchange_stripes};
        const uint64_t core_w_off = cfg.offset_weight + (cfg.weight_per_core_sliced ? c * cfg.weight_core_stride : 0ULL);
        const uint64_t core_whi_off = plane1_base_off + (cfg.weight_per_core_sliced ? c * cfg.weight_hi_core_stride : 0ULL);
        const uint64_t core_q_off = cfg.offset_scale_zp + (cfg.weight_per_core_sliced ? c * cfg.scale_core_stride : 0ULL);
        const uint32_t w_n_base = cfg.weight_per_core_sliced ? 0u : n_base;

        if (single_k) {
            const uint32_t lm_sn = cfg.weight_lane_major_slice_n;
            // Fast double-buffered N-tile pipeline (K fits completely in LMEM!)
            if (tiling.preload_all_scale_zp) {
                st.emit_dma_tensor(
                    lm_sn ? make_s2l_scale_zp_lane_major(n_len, lm_sn, ng_total,
                                                         cfg.tag_scale_zp, core_q_off,
                                                         w_n_base, lmem.q_addr[0], cfg.sym_zp_bf16)
                          : make_s2l_scale_zp(n_len, ng_total, ng_total,
                                              cfg.tag_scale_zp, core_q_off,
                                              w_n_base, 0, lmem.q_addr[0], cfg.sym_zp_bf16),
                    PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
            }

            const uint32_t num_n_tiles = div_up(n_len, tiling.tn);
            const uint32_t stripes_per_m = div_up(num_n_tiles, exchange_coalesce);
            const uint32_t num_stripes = static_cast<uint32_t>(exchange_stripes.size());
            const bool is_nvfp4 = is_nvfp4_weight(cfg.weight_bits, cfg.sym_zp_bf16, cfg.group_size);
            const bool expand_all = tiling.preload_all_scale_zp && cfg.sym_zp_bf16 && !is_nvfp4;
            uint32_t m_idx = 0;
            bool has_pending_drain = false;
            uint32_t pending_drain_s = 0;
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tiling.tm, ++m_idx) {
                const uint32_t tm = std::min(tiling.tm, cfg.M - m_off);

                if (expand_all) {
                    // One M tile. Keep the bitwise expansion (including NaN
                    // payloads) concurrent with the first X and W reads.
                    st.parallel_begin();
                    emit_expand_sym_scale_2b_lmem(st, n_len, ng_total, cfg.sym_zp_bf16,
                                                   lmem.q_addr[0], lmem.dq_addr);
                }
                // Load X slice [tm, K] once for all N-tiles of this M-tile
                st.emit_dma_tensor(
                    make_s2l_x(tm, cfg.K, cfg.K, cfg.tag_input, cfg.offset_input,
                               m_off, 0, lmem.x_addr[0]),
                    PatchRole::Input, PatchRole::None, cfg.patch_slot_id);

                auto load_n_tile = [&](uint32_t t_idx) {
                    uint32_t local_n_off = t_idx * tiling.tn;
                    uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    uint32_t buf = t_idx & 1u;
                    st.emit_dma_tensor(
                        lm_sn ? make_s2l_weight_lane_major(tn, lm_sn, K_p0,
                                                           cfg.tag_weight, core_w_off,
                                                           w_n_base + local_n_off, lmem.w_addr[buf])
                              : make_s2l_weight(tn, K_p0, K_p0,
                                                cfg.tag_weight, core_w_off,
                                                w_n_base + local_n_off, 0, lmem.w_addr[buf]),
                        PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                    if (K_p1 > 0) {
                        st.emit_dma_tensor(
                            (lm_sn && (K_p1 % kEuBytes) == 0)
                                ? make_s2l_weight_lane_major(tn, lm_sn, K_p1,
                                                             cfg.tag_weight, core_whi_off,
                                                             w_n_base + local_n_off, lmem.w_hi_addr[buf])
                                : make_s2l_weight(tn, K_p1, K_p1,
                                                  cfg.tag_weight, core_whi_off,
                                                  w_n_base + local_n_off, 0, lmem.w_hi_addr[buf]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                    }
                    if (!tiling.preload_all_scale_zp) {
                        st.emit_dma_tensor(
                            lm_sn ? make_s2l_scale_zp_lane_major(tn, lm_sn, ng_total,
                                                                 cfg.tag_scale_zp, core_q_off,
                                                                 w_n_base + local_n_off, lmem.q_addr[buf],
                                                                 cfg.sym_zp_bf16)
                                  : make_s2l_scale_zp(tn, ng_total, ng_total,
                                                      cfg.tag_scale_zp, core_q_off,
                                                      w_n_base + local_n_off, 0, lmem.q_addr[buf],
                                                      cfg.sym_zp_bf16),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                    }
                };

                auto store_n_tile = [&](uint32_t t_idx) {
                    uint32_t local_n_off = t_idx * tiling.tn;
                    uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    uint32_t buf = t_idx & 1u;
                    if (reduce) {
                        const uint32_t s = m_idx * stripes_per_m + (t_idx / exchange_coalesce);
                        return stripe.stage_subtile(s, t_idx, lmem.y_out_addr[buf]);
                    }
                    st.emit_dma_tensor(
                        make_l2s_y(tm, tn, out_n_stride, lmem.y_out_addr[buf],
                                   cfg.tag_output, cfg.offset_output,
                                   m_off, cfg.out_n_offset + n_base + local_n_off),
                        PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
                };

                // Prologue: prefetch tile 0
                load_n_tile(0);
                if (expand_all) st.parallel_end();

                for (uint32_t t = 0; t < num_n_tiles; ++t) {
                    uint32_t local_n_off = t * tiling.tn;
                    uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    uint32_t buf = t & 1u;
                    const uint32_t q_elem_b = is_nvfp4 ? 2u : 4u;
                    uint32_t q_lmem = tiling.preload_all_scale_zp
                                          ? (lmem.q_addr[0] + (local_n_off / kNpuNum) * ng_total * q_elem_b)
                                          : lmem.q_addr[buf];

                    st.parallel_begin();
                    // Drain completed previous stripe inside parallel region (overlapped with BDC!)
                    // before staging any subtile that could reuse the same L2 half on this core.
                    if (has_pending_drain) {
                        stripe.drain(pending_drain_s);
                        has_pending_drain = false;
                    }
                    if (t + 1 < num_n_tiles) load_n_tile(t + 1);
                    if (t > 0) store_n_tile(t - 1);

                    // BDC: dq2 / LMEM unpack (W_raw -> DQ) + sMM2 (+ wc_ts for M==1)
                    const auto dq = lmem.dq_addr + buf * lmem.dq_stride;
                    emit_dequant_weight_tile(st, tn, cfg.K, cfg.group_size,
                                             cfg.weight_bits, cfg.weight_signed,
                                             lmem.w_addr[buf], lmem.w_hi_addr[buf],
                                             lmem.u8_q_addr, q_lmem, dq,
                                             cfg.sym_zp_bf16, expand_all,
                                             w5_layout_for_k(cfg.K));
                    if (tiling.use_decode_transpose_path) {
                        st.emit_mm2(make_mm2_nt(tn, cfg.K, tm,
                                                dq, lmem.x_addr[0],
                                                lmem.y_t_addr, /*accumulate=*/false));
                        st.emit_cw_bc(make_wc_ts_2d(tm, tn, lmem.y_t_addr, lmem.y_out_addr[buf]));
                    } else {
                        st.emit_mm2(make_mm2_nt(tm, cfg.K, tn,
                                                lmem.x_addr[0], dq,
                                                lmem.y_out_addr[buf], /*accumulate=*/false));
                    }
                    st.parallel_end();
                    if (reduce && t && (t % exchange_coalesce) == 0u) {
                        const uint32_t s = m_idx * stripes_per_m + ((t - 1u) / exchange_coalesce);
                        stripe.kick_cdma(s);
                        if (s > 0u) {
                            if (s + 1u < num_stripes &&
                                exchange_stripes[s + 1u].elems != exchange_stripes[s - 1u].elems) {
                                stripe.drain(s - 1u);
                                stripe.guard_l2_resize(s - 1u, s + 1u);
                            } else {
                                has_pending_drain = true;
                                pending_drain_s = s - 1u;
                            }
                        }
                    }
                }

                // Epilogue for this M-tile: store final tile
                if (has_pending_drain) {
                    stripe.drain(pending_drain_s);
                    has_pending_drain = false;
                }
                store_n_tile(num_n_tiles - 1);
                if (reduce) {
                    const uint32_t s = m_idx * stripes_per_m + ((num_n_tiles - 1u) / exchange_coalesce);
                    stripe.kick_cdma(s);
                    if (s > 0u) {
                        if (s + 1u == num_stripes ||
                            exchange_stripes[s + 1u].elems != exchange_stripes[s - 1u].elems) {
                            stripe.drain(s - 1u);
                            stripe.guard_l2_resize(s - 1u, s + 1u);
                        } else {
                            has_pending_drain = true;
                            pending_drain_s = s - 1u;
                        }
                    }
                    if (s + 1u == num_stripes) {
                        stripe.rendezvous(num_stripes);
                        stripe.drain(s);
                    }
                }
            }
        } else if (tiling.use_k_outer_resident_y) {
            // Generic K-Outer Resident-Y Multi-K Pipeline:
            // Loads X[tm, tk] ONCE per K-tile, streams all N-tiles with ping-pong W/Q,
            // accumulates into Y_all[t] in LMEM, and overlaps L2S store (+ C2C exchange!)
            // across stripes and across consecutive M-passes (when tm < M)!
            const uint32_t num_n_tiles = div_up(n_len, tiling.tn);
            const uint32_t num_k_tiles = div_up(cfg.K, tiling.tk);
            const uint32_t stripes_per_m = div_up(num_n_tiles, exchange_coalesce);
            const uint32_t num_stripes = static_cast<uint32_t>(exchange_stripes.size());

            uint32_t m_idx = 0;
            bool has_pending_drain = false;
            uint32_t pending_drain_s = 0;
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tiling.tm, ++m_idx) {
                const uint32_t tm = std::min(tiling.tm, cfg.M - m_off);

                for (uint32_t k_idx = 0; k_idx < num_k_tiles; ++k_idx) {
                    const uint32_t k_off = k_idx * tiling.tk;
                    const uint32_t tk = std::min(tiling.tk, cfg.K - k_off);
                    const uint32_t tk_p0 = plane0_k_bytes_for(tk, cfg.weight_bits);
                    const uint32_t k_p0_off = plane0_k_bytes_for(k_off, cfg.weight_bits);
                    const uint32_t tk_p1 = plane1_k_bytes_for(tk, cfg.weight_bits);
                    const uint32_t k_p1_off = plane1_k_bytes_for(k_off, cfg.weight_bits);
                    const uint32_t ng_tile = tk / cfg.group_size;
                    const uint32_t grp_off = k_off / cfg.group_size;
                    const bool accum = (k_idx > 0);
                    const bool is_last_k = (k_idx + 1 == num_k_tiles);

                    // Load X[tm, tk] ONCE for all N-tiles of this K-tile!
                    st.emit_dma_tensor(
                        make_s2l_x(tm, tk, cfg.K, cfg.tag_input, cfg.offset_input,
                                   m_off, k_off, lmem.x_addr[0]),
                        PatchRole::Input, PatchRole::None, cfg.patch_slot_id);

                    auto load_wn = [&](uint32_t t_idx) {
                        uint32_t local_n_off = t_idx * tiling.tn;
                        uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                        uint32_t buf = t_idx & 1u;
                        st.emit_dma_tensor(
                            make_s2l_weight(tn, tk_p0, K_p0,
                                            cfg.tag_weight, core_w_off,
                                            w_n_base + local_n_off, k_p0_off, lmem.w_addr[buf]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        if (tk_p1 > 0) {
                            st.emit_dma_tensor(
                                make_s2l_weight(tn, tk_p1, K_p1,
                                                cfg.tag_weight, core_whi_off,
                                                w_n_base + local_n_off, k_p1_off, lmem.w_hi_addr[buf]),
                                PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        }
                        st.emit_dma_tensor(
                            make_s2l_scale_zp(tn, ng_tile, ng_total,
                                              cfg.tag_scale_zp, core_q_off,
                                              w_n_base + local_n_off, grp_off, lmem.q_addr[buf],
                                              cfg.sym_zp_bf16),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                    };

                    auto store_y_slot = [&](uint32_t t_idx) {
                        uint32_t local_n_off = t_idx * tiling.tn;
                        uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                        uint32_t y_slot_addr = lmem.y_all_base_addr + t_idx * lmem.y_all_slot_stride;
                        if (reduce) {
                            const uint32_t s = m_idx * stripes_per_m + (t_idx / exchange_coalesce);
                            return stripe.stage_subtile(s, t_idx, y_slot_addr);
                        }
                        st.emit_dma_tensor(
                            make_l2s_y(tm, tn, out_n_stride, y_slot_addr,
                                       cfg.tag_output, cfg.offset_output,
                                       m_off, cfg.out_n_offset + n_base + local_n_off),
                            PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
                    };

                    load_wn(0);
                    for (uint32_t t = 0; t < num_n_tiles; ++t) {
                        const uint32_t local_n_off = t * tiling.tn;
                        const uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                        const uint32_t buf = t & 1u;
                        const uint32_t y_slot_addr = lmem.y_all_base_addr + t * lmem.y_all_slot_stride;

                        st.parallel_begin();
                        // Overlap draining completed previous stripe with BDC!
                        if (has_pending_drain) {
                            stripe.drain(pending_drain_s);
                            has_pending_drain = false;
                        }
                        if (t + 1 < num_n_tiles) load_wn(t + 1);
                        if (is_last_k && t > 0) store_y_slot(t - 1);

                        const auto dq = lmem.dq_addr + buf * lmem.dq_stride;
                        emit_dequant_weight_tile(st, tn, tk, cfg.group_size,
                                                 cfg.weight_bits, cfg.weight_signed,
                                                 lmem.w_addr[buf], lmem.w_hi_addr[buf],
                                                 lmem.u8_q_addr, lmem.q_addr[buf], dq,
                                                 cfg.sym_zp_bf16, false,
                                                 w5_layout_for_k(cfg.K));
                        if (!accum) {
                            st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                    lmem.x_addr[0], dq,
                                                    y_slot_addr, /*accumulate=*/false));
                        } else {
                            st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                    lmem.x_addr[0], dq,
                                                    lmem.y_part_addr, /*accumulate=*/false));
                            st.emit_ar(make_bf16_add_2d(tm, tn,
                                                        y_slot_addr, y_slot_addr,
                                                        lmem.y_part_addr));
                        }
                        st.parallel_end();
                        if (reduce && is_last_k && t && (t % exchange_coalesce) == 0u) {
                            const uint32_t s = m_idx * stripes_per_m + ((t - 1u) / exchange_coalesce);
                            stripe.kick_cdma(s);
                            if (s > 0u) {
                                if (s + 1u < num_stripes &&
                                    exchange_stripes[s + 1u].elems != exchange_stripes[s - 1u].elems) {
                                    stripe.drain(s - 1u);
                                    stripe.guard_l2_resize(s - 1u, s + 1u);
                                } else {
                                    has_pending_drain = true;
                                    pending_drain_s = s - 1u;
                                }
                            }
                        }
                    }
                    if (is_last_k) {
                        if (has_pending_drain) {
                            stripe.drain(pending_drain_s);
                            has_pending_drain = false;
                        }
                        store_y_slot(num_n_tiles - 1);
                        if (reduce) {
                            const uint32_t s = m_idx * stripes_per_m + ((num_n_tiles - 1u) / exchange_coalesce);
                            stripe.kick_cdma(s);
                            if (s > 0u) {
                                if (s + 1u == num_stripes ||
                                    exchange_stripes[s + 1u].elems != exchange_stripes[s - 1u].elems) {
                                    stripe.drain(s - 1u);
                                    stripe.guard_l2_resize(s - 1u, s + 1u);
                                } else {
                                    has_pending_drain = true;
                                    pending_drain_s = s - 1u;
                                }
                            }
                            if (s + 1u == num_stripes) {
                                stripe.rendezvous(num_stripes);
                                stripe.drain(s);
                            }
                        }
                    }
                }
            }
        } else {
            // Multi-K-tile path (arbitrary huge K, e.g. K > LMEM budget):
            // Accumulates across K-tiles directly in LMEM,
            // with ping-pong double buffering on (X_k, W_k, Q_k)!
            const uint32_t num_n_tiles = div_up(n_len, tiling.tn);
            const uint32_t num_k_tiles = div_up(cfg.K, tiling.tk);
            const uint32_t num_m_tiles = div_up(cfg.M, tiling.tm);
            const uint32_t stripes_per_m = div_up(num_n_tiles, exchange_coalesce);
            const uint32_t total_tiles = num_m_tiles * num_n_tiles;

            if (reduce) {
                const uint32_t num_stripes = static_cast<uint32_t>(exchange_stripes.size());
                auto tile_stripe_idx = [&](uint32_t m_idx, uint32_t t) -> uint32_t {
                    return m_idx * stripes_per_m + (t / exchange_coalesce);
                };
                auto is_stripe_end = [&](uint32_t t) -> bool {
                    return ((t + 1u) % exchange_coalesce == 0u) || (t + 1u == num_n_tiles);
                };

                for (uint32_t flat = 0; flat < total_tiles; ++flat) {
                    const uint32_t m_idx = flat / num_n_tiles;
                    const uint32_t t = flat % num_n_tiles;
                    const uint32_t m_off = m_idx * tiling.tm;
                    const uint32_t tm = std::min(tiling.tm, cfg.M - m_off);
                    const uint32_t local_n_off = t * tiling.tn;
                    const uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    const uint32_t y_buf = flat & 1u;

                    const bool has_prev = (flat > 0u);
                    const uint32_t prev_m_idx = has_prev ? ((flat - 1u) / num_n_tiles) : 0u;
                    const uint32_t prev_t = has_prev ? ((flat - 1u) % num_n_tiles) : 0u;
                    const uint32_t prev_s = has_prev ? tile_stripe_idx(prev_m_idx, prev_t) : 0u;
                    const bool prev_ends_stripe = has_prev && is_stripe_end(prev_t);

                    auto load_k_tile = [&](uint32_t k_idx) {
                        uint32_t k_off = k_idx * tiling.tk;
                        uint32_t tk = std::min(tiling.tk, cfg.K - k_off);
                        uint32_t tk_p0 = plane0_k_bytes_for(tk, cfg.weight_bits);
                        uint32_t k_p0_off = plane0_k_bytes_for(k_off, cfg.weight_bits);
                        uint32_t tk_p1 = plane1_k_bytes_for(tk, cfg.weight_bits);
                        uint32_t k_p1_off = plane1_k_bytes_for(k_off, cfg.weight_bits);
                        uint32_t ng_tile = tk / cfg.group_size;
                        uint32_t grp_off = k_off / cfg.group_size;
                        uint32_t kb = k_idx & 1u;

                        st.emit_dma_tensor(
                            make_s2l_x(tm, tk, cfg.K, cfg.tag_input, cfg.offset_input,
                                       m_off, k_off, lmem.x_addr[kb]),
                            PatchRole::Input, PatchRole::None, cfg.patch_slot_id);
                        st.emit_dma_tensor(
                            make_s2l_weight(tn, tk_p0, K_p0,
                                            cfg.tag_weight, core_w_off,
                                            w_n_base + local_n_off, k_p0_off, lmem.w_addr[kb]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        if (tk_p1 > 0) {
                            st.emit_dma_tensor(
                                make_s2l_weight(tn, tk_p1, K_p1,
                                                cfg.tag_weight, core_whi_off,
                                                w_n_base + local_n_off, k_p1_off, lmem.w_hi_addr[kb]),
                                PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        }
                        st.emit_dma_tensor(
                            make_s2l_scale_zp(tn, ng_tile, ng_total,
                                              cfg.tag_scale_zp, core_q_off,
                                              w_n_base + local_n_off, grp_off, lmem.q_addr[kb],
                                              cfg.sym_zp_bf16),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                    };

                    load_k_tile(0u);
                    for (uint32_t k_idx = 0; k_idx < num_k_tiles; ++k_idx) {
                        uint32_t k_off = k_idx * tiling.tk;
                        uint32_t tk = std::min(tiling.tk, cfg.K - k_off);
                        uint32_t kb = k_idx & 1u;
                        bool accum = (k_idx > 0u);

                        st.parallel_begin();
                        if (k_idx + 1u < num_k_tiles) load_k_tile(k_idx + 1u);
                        if (k_idx == 0u && has_prev) {
                            stripe.stage_subtile(prev_s, prev_t, lmem.y_out_addr[(flat - 1u) & 1u]);
                        }
                        if (k_idx == 1u && prev_ends_stripe && prev_s > 0u) {
                            stripe.drain(prev_s - 1u);
                        }

                        emit_dequant_weight_tile(st, tn, tk, cfg.group_size,
                                                 cfg.weight_bits, cfg.weight_signed,
                                                 lmem.w_addr[kb], lmem.w_hi_addr[kb],
                                                 lmem.u8_q_addr, lmem.q_addr[kb], lmem.dq_addr,
                                                 cfg.sym_zp_bf16, false,
                                                 w5_layout_for_k(cfg.K));
                        if (!accum) {
                            st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                    lmem.x_addr[kb], lmem.dq_addr,
                                                    lmem.y_out_addr[y_buf], /*accumulate=*/false));
                        } else {
                            st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                    lmem.x_addr[kb], lmem.dq_addr,
                                                    lmem.y_part_addr, /*accumulate=*/false));
                            st.emit_ar(make_bf16_add_2d(tm, tn,
                                                        lmem.y_out_addr[y_buf],
                                                        lmem.y_out_addr[y_buf],
                                                        lmem.y_part_addr));
                        }
                        st.parallel_end();
                        if (k_idx == 0u && prev_ends_stripe) {
                            stripe.kick_cdma(prev_s);
                        } else if (k_idx == 1u && prev_ends_stripe && prev_s > 0u) {
                            stripe.guard_l2_resize(prev_s - 1u, prev_s + 1u);
                        }
                    }
                }
                // Epilogue: stage last tile, kick final CDMA, drain last two stripes
                const uint32_t last_flat = total_tiles - 1u;
                const uint32_t last_t = last_flat % num_n_tiles;
                const uint32_t last_s = num_stripes - 1u;
                stripe.stage_subtile(last_s, last_t, lmem.y_out_addr[last_flat & 1u]);
                stripe.kick_cdma(last_s);
                if (last_s > 0u) stripe.drain(last_s - 1u);
                stripe.rendezvous(num_stripes);
                stripe.drain(last_s);
            } else {
                for (uint32_t m_off = 0; m_off < cfg.M; m_off += tiling.tm) {
                    const uint32_t tm = std::min(tiling.tm, cfg.M - m_off);

                    for (uint32_t t = 0; t < num_n_tiles; ++t) {
                        const uint32_t local_n_off = t * tiling.tn;
                        const uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                        const uint32_t y_buf = t & 1u;

                        auto load_k_tile = [&](uint32_t k_idx) {
                            uint32_t k_off = k_idx * tiling.tk;
                            uint32_t tk = std::min(tiling.tk, cfg.K - k_off);
                            uint32_t tk_p0 = plane0_k_bytes_for(tk, cfg.weight_bits);
                            uint32_t k_p0_off = plane0_k_bytes_for(k_off, cfg.weight_bits);
                            uint32_t tk_p1 = plane1_k_bytes_for(tk, cfg.weight_bits);
                            uint32_t k_p1_off = plane1_k_bytes_for(k_off, cfg.weight_bits);
                            uint32_t ng_tile = tk / cfg.group_size;
                            uint32_t grp_off = k_off / cfg.group_size;
                            uint32_t kb = k_idx & 1u;

                            st.emit_dma_tensor(
                                make_s2l_x(tm, tk, cfg.K, cfg.tag_input, cfg.offset_input,
                                           m_off, k_off, lmem.x_addr[kb]),
                                PatchRole::Input, PatchRole::None, cfg.patch_slot_id);
                            st.emit_dma_tensor(
                                make_s2l_weight(tn, tk_p0, K_p0,
                                                cfg.tag_weight, core_w_off,
                                                w_n_base + local_n_off, k_p0_off, lmem.w_addr[kb]),
                                PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                            if (tk_p1 > 0) {
                                st.emit_dma_tensor(
                                    make_s2l_weight(tn, tk_p1, K_p1,
                                                    cfg.tag_weight, core_whi_off,
                                                    w_n_base + local_n_off, k_p1_off, lmem.w_hi_addr[kb]),
                                    PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                            }
                            st.emit_dma_tensor(
                                make_s2l_scale_zp(tn, ng_tile, ng_total,
                                                  cfg.tag_scale_zp, core_q_off,
                                                  w_n_base + local_n_off, grp_off, lmem.q_addr[kb],
                                                  cfg.sym_zp_bf16),
                                PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                        };

                        load_k_tile(0);
                        for (uint32_t k_idx = 0; k_idx < num_k_tiles; ++k_idx) {
                            uint32_t k_off = k_idx * tiling.tk;
                            uint32_t tk = std::min(tiling.tk, cfg.K - k_off);
                            uint32_t kb = k_idx & 1u;
                            bool accum = (k_idx > 0);

                            st.parallel_begin();
                            if (k_idx + 1 < num_k_tiles) load_k_tile(k_idx + 1);
                            if (k_idx == 0 && t > 0) {
                                // Overlap storing previous N-tile's Y with first K-tile compute
                                uint32_t prev_off = (t - 1) * tiling.tn;
                                uint32_t prev_tn = std::min(tiling.tn, n_len - prev_off);
                                st.emit_dma_tensor(
                                    make_l2s_y(tm, prev_tn, out_n_stride, lmem.y_out_addr[(t - 1) & 1u],
                                               cfg.tag_output, cfg.offset_output,
                                               m_off, cfg.out_n_offset + n_base + prev_off),
                                    PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
                            }

                            emit_dequant_weight_tile(st, tn, tk, cfg.group_size,
                                                     cfg.weight_bits, cfg.weight_signed,
                                                     lmem.w_addr[kb], lmem.w_hi_addr[kb],
                                                     lmem.u8_q_addr, lmem.q_addr[kb], lmem.dq_addr,
                                                     cfg.sym_zp_bf16, false,
                                                     w5_layout_for_k(cfg.K));
                            if (tiling.use_decode_transpose_path) {
                                if (!accum) {
                                    st.emit_mm2(make_mm2_nt(tn, tk, tm,
                                                            lmem.dq_addr, lmem.x_addr[kb],
                                                            lmem.y_t_addr, /*accumulate=*/false));
                                } else {
                                    st.emit_mm2(make_mm2_nt(tn, tk, tm,
                                                            lmem.dq_addr, lmem.x_addr[kb],
                                                            lmem.y_part_addr, /*accumulate=*/false));
                                    st.emit_ar(make_bf16_add_2d(tn, tm,
                                                                lmem.y_t_addr, lmem.y_t_addr,
                                                                lmem.y_part_addr));
                                }
                                if (k_idx + 1 == num_k_tiles) {
                                    st.emit_cw_bc(make_wc_ts_2d(tm, tn, lmem.y_t_addr, lmem.y_out_addr[y_buf]));
                                }
                            } else {
                                if (!accum) {
                                    st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                            lmem.x_addr[kb], lmem.dq_addr,
                                                            lmem.y_out_addr[y_buf], /*accumulate=*/false));
                                } else {
                                    st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                            lmem.x_addr[kb], lmem.dq_addr,
                                                            lmem.y_part_addr, /*accumulate=*/false));
                                    st.emit_ar(make_bf16_add_2d(tm, tn,
                                                                lmem.y_out_addr[y_buf],
                                                                lmem.y_out_addr[y_buf],
                                                                lmem.y_part_addr));
                                }
                            }
                            st.parallel_end();
                        }
                    }

                    // Store last N-tile's Y
                    uint32_t last_off = (num_n_tiles - 1) * tiling.tn;
                    uint32_t last_tn = std::min(tiling.tn, n_len - last_off);
                    st.emit_dma_tensor(
                        make_l2s_y(tm, last_tn, out_n_stride, lmem.y_out_addr[(num_n_tiles - 1) & 1u],
                                   cfg.tag_output, cfg.offset_output,
                                   m_off, cfg.out_n_offset + n_base + last_off),
                        PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
                }
            }
        }
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.end_msg_id);
    }

    if (reduce) exchange->sequence += static_cast<uint32_t>(exchange_stripes.size());
    return tiling;
}

MultiCoreCmdBuffer jit_dq2_matmul_4core(const Dq2MatMulConfig& cfg,
                                        Dq2MatMulTilingInfo* out_tiling,
                                        uint32_t num_cores,
                                        uint32_t core_start) {
    MultiCoreCmdBuffer buf(num_cores, core_start);
    Dq2MatMulTilingInfo t = emit_dq2_matmul_4core(buf, cfg);
    buf.finalize();
    if (out_tiling) *out_tiling = t;
    return buf;
}

// ============================================================================
// Generic Multi-Projection Shared-Input Quantized MatMul
// ============================================================================

namespace {

void emit_mm_ar_cast(CoreCmdStream& st, TiuPrec dst_p, TiuPrec src_p,
                     uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Cast;
    a.tsk_opd_num = 1;
    a.opt_res0_prec = dst_p;
    a.opt_opd0_prec = src_p;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src;
    st.emit_ar(a);
}

void emit_mm_ar_bin(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                    uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = s1;
    st.emit_ar(a);
}

void emit_mm_ar_const(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                      uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t imm) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_opd1_const = 1;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = imm;
    st.emit_ar(a);
}

void emit_mm_ar_clamp_f32(CoreCmdStream& st, uint32_t c, uint32_t w,
                          uint32_t dst, uint32_t src, float lo, float hi) {
    uint32_t lo_u = 0, hi_u = 0;
    std::memcpy(&lo_u, &lo, sizeof(lo_u));
    std::memcpy(&hi_u, &hi, sizeof(hi_u));
    ArDesc cl;
    cl.tsk_eu_typ = ArEuType::Clamp;
    cl.tsk_opd_num = 3;
    cl.opt_opd1_const = 1;
    cl.opt_opd2_const = 1;
    cl.opt_opd2_sign = 1;
    cl.opt_res0_prec = TiuPrec::Fp32;
    cl.opt_opd0_prec = TiuPrec::Fp32;
    cl.opt_opd1_prec = TiuPrec::Fp32;
    cl.opt_opd2_prec = TiuPrec::Fp32;
    cl.res0_c = static_cast<uint16_t>(c);
    cl.res0_w = static_cast<uint16_t>(w);
    cl.res0_addr = dst;
    cl.opd0_addr = src;
    cl.opd1_addr = lo_u;
    cl.opd2_addr = hi_u;
    st.emit_ar(cl);
}

void emit_mm_ar_bcast_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                        uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1_col) {
    const uint32_t eu = kEuBytes / (prec == TiuPrec::Fp32 ? 4u : 2u);
    const uint32_t slices = div_up(c, kNpuNum);
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = s1_col;
    a.opd1_n_str = slices * eu;
    a.opd1_c_str = eu;
    a.opd1_h_str = 0;
    a.opd1_w_str = 0;
    st.emit_ar(a);
}

void emit_mm_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                        uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1_bc) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = s1_bc;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

void emit_mm_lane_bcast_f32(CoreCmdStream& st, uint32_t w, uint32_t dst_bc, uint32_t src_lane0) {
    CwBcDesc bc;
    bc.tsk_eu_typ = CwBcEuType::LBc;
    bc.opt_res0_prec = TiuPrec::Fp32;
    bc.res0_n = 1;
    bc.res0_c = static_cast<uint16_t>(kNpuNum);
    bc.res0_h = 1;
    bc.res0_w = static_cast<uint16_t>(w);
    bc.opd0_c = 1;
    bc.opd0_w = static_cast<uint16_t>(w);
    bc.res0_addr = dst_bc;
    bc.opd0_addr = src_lane0;
    st.emit_cw_bc(bc);
}

DmaTensorDesc make_s2l_f32_bias(uint32_t tn, uint8_t tag_bias, uint64_t offset_bias,
                                uint32_t n_abs, uint32_t dst_lmem) {
    uint32_t w_eu = align_up(tn, kEuBytes / 4u);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Fp32;
    d.src_nsize = 1; d.src_csize = 1; d.src_hsize = 1; d.src_wsize = static_cast<uint16_t>(tn);
    d.src_nstride = tn; d.src_cstride = tn; d.src_hstride = tn; d.src_wstride = 1;
    d.dst_nsize = 1; d.dst_csize = 1; d.dst_hsize = 1; d.dst_wsize = static_cast<uint16_t>(tn);
    d.dst_nstride = w_eu; d.dst_cstride = w_eu; d.dst_hstride = w_eu; d.dst_wstride = 1;
    d.src_addr = make_tagged_addr(tag_bias, offset_bias + static_cast<uint64_t>(n_abs) * 4ULL);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_f32_bias_col(uint32_t tn, uint8_t tag_bias, uint64_t offset_bias,
                                    uint32_t n_abs, uint32_t dst_lmem) {
    const uint32_t eu = kEuBytes / 4u;
    const uint32_t slices = div_up(tn, kNpuNum);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Fp32;
    d.src_nsize = 1; d.src_csize = static_cast<uint16_t>(tn); d.src_hsize = 1; d.src_wsize = 1;
    d.src_nstride = tn; d.src_cstride = 1; d.src_hstride = 1; d.src_wstride = 1;
    d.dst_nsize = 1; d.dst_csize = static_cast<uint16_t>(tn); d.dst_hsize = 1; d.dst_wsize = 1;
    d.dst_nstride = slices * eu; d.dst_cstride = eu; d.dst_hstride = eu; d.dst_wstride = 1;
    d.src_addr = make_tagged_addr(tag_bias, offset_bias + static_cast<uint64_t>(n_abs) * 4ULL);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

} // namespace

uint32_t emit_dq2_multi_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                     const Dq2MultiMatMulConfig& cfg) {
    if (cfg.M == 0 || cfg.K == 0 || cfg.projs.empty()) {
        throw std::invalid_argument("Dq2MultiMatMulConfig: invalid M, K, or empty projs");
    }
    bool any_bias = false;
    for (const auto& pr : cfg.projs) any_bias |= pr.has_bias;

    if (cfg.projs.size() == 1 && !any_bias) {
        Dq2MatMulConfig single;
        single.M = cfg.M;
        single.K = cfg.K;
        single.N = cfg.projs[0].N;
        single.group_size = cfg.projs[0].group_size;
        single.weight_bits = cfg.projs[0].weight_bits;
        single.weight_signed = cfg.projs[0].weight_signed;
        single.sym_zp_bf16 = cfg.projs[0].sym_zp_bf16;
        single.tag_input = cfg.tag_input;
        single.offset_input = cfg.offset_input;
        single.tag_output = cfg.projs[0].tag_output;
        single.offset_output = cfg.projs[0].offset_output;
        single.tag_scale_zp = cfg.projs[0].tag_scale_zp;
        single.offset_scale_zp = cfg.projs[0].offset_scale_zp;
        single.tag_weight = cfg.projs[0].tag_weight;
        single.offset_weight = cfg.projs[0].offset_weight;
        single.offset_weight_hi = cfg.projs[0].offset_weight_hi;
        single.patch_slot_id = cfg.projs[0].patch_slot_id;
        single.allow_k_outer_resident_y = cfg.allow_k_outer_resident_y;
        single.emit_barriers = cfg.emit_barriers;
        single.start_msg_id = cfg.start_msg_id;
        single.end_msg_id = cfg.end_msg_id;
        return emit_dq2_matmul_4core(cmd_buf, single).peak_lmem_bytes_per_lane;
    }

    const uint32_t num_cores = cmd_buf.num_cores();
    const bool decode_path = (cfg.M <= kNpuNum);
    const size_t n_projs = cfg.projs.size();

    // Validate & partition each projection across active cores
    struct ProjMeta {
        uint32_t core_n_start[kCoreNum] = {0};
        uint32_t core_n_len[kCoreNum] = {0};
        uint32_t max_core_n = 0;
        uint32_t tn = 0;
        uint32_t K_p0 = 0;
        uint32_t K_p1 = 0;
        uint64_t plane1_off = 0;
        uint32_t ng_total = 0;
    };
    std::vector<ProjMeta> metas(n_projs);
    bool any_split_plane = false;
    bool any_mxfp4 = false;
    uint32_t max_p1 = 0, max_ng = 0;

    for (size_t p = 0; p < n_projs; ++p) {
        const auto& pr = cfg.projs[p];
        Dq2MatMulConfig check;
        check.M = cfg.M; check.K = cfg.K; check.N = pr.N;
        check.group_size = pr.group_size; check.weight_bits = pr.weight_bits;
        validate_config(check);
        partition_n_cores(pr.N, num_cores, metas[p].core_n_start, metas[p].core_n_len);
        metas[p].max_core_n = *std::max_element(metas[p].core_n_len, metas[p].core_n_len + num_cores);
        metas[p].K_p0 = plane0_k_bytes_for(cfg.K, pr.weight_bits);
        metas[p].K_p1 = plane1_k_bytes_for(cfg.K, pr.weight_bits);
        metas[p].plane1_off = pr.offset_weight_hi
                                  ? pr.offset_weight_hi
                                  : (pr.offset_weight + static_cast<uint64_t>(pr.N) * metas[p].K_p0);
        metas[p].ng_total = cfg.K / pr.group_size;
        if (metas[p].K_p1 > 0) any_split_plane = true;
        if (is_mxfp4_weight(pr.weight_bits, pr.sym_zp_bf16)) any_mxfp4 = true;
        max_p1 = std::max(max_p1, metas[p].K_p1);
        max_ng = std::max(max_ng, metas[p].ng_total);
    }

    // Find unified single-K tiling (common tm, per-projection tn <= tn_cap)
    std::vector<uint32_t> tm_cands;
    if (decode_path) {
        tm_cands.push_back(cfg.M);
    } else {
        for (uint32_t c : {512u, 256u, 128u, 64u, 32u, 16u, 8u, 1u}) {
            uint32_t v = std::min(cfg.M, c);
            if (v > 0 && std::find(tm_cands.begin(), tm_cands.end(), v) == tm_cands.end()) {
                tm_cands.push_back(v);
            }
        }
    }

    auto calc_unified_lmem = [&](uint32_t tm, uint32_t max_tn,
                                 uint32_t& x_a, uint32_t w_a[2], uint32_t whi_a[2],
                                 uint32_t& u8q_a, uint32_t q_a[2], uint32_t& dq_a,
                                 uint32_t& dq_bytes_out,
                                 uint32_t& yt_a, uint32_t y_a[2],
                                 uint32_t b_a[2], uint32_t& b_bc_a) -> uint32_t {
        uint32_t cur = 0;
        const uint32_t x_lanes = div_up(tm, kNpuNum);
        const uint32_t w_lanes = div_up(max_tn, kNpuNum);

        x_a = cur;
        cur += align64(x_lanes * bf16_eu_stride(cfg.K) * 2u);

        // A narrow W8 auxiliary projection can have the widest rows but
        // only one lane group. Size each slot for the largest actual tile.
        uint32_t w_one = 0;
        for (const auto& m : metas) {
            const auto lanes = div_up(std::min(max_tn, m.max_core_n), kNpuNum);
            w_one = std::max(w_one, align64(lanes * u8_eu_stride(m.K_p0)));
        }
        w_a[0] = cur; cur += w_one;
        w_a[1] = cur; cur += w_one;

        if (any_split_plane) {
            uint32_t whi_one = align64(w_lanes * u8_eu_stride(max_p1));
            whi_a[0] = cur; cur += whi_one;
            whi_a[1] = cur; cur += whi_one;
        } else {
            whi_a[0] = whi_a[1] = 0;
        }
        if (any_split_plane || any_mxfp4) {
            u8q_a = cur; cur += align64(w_lanes * u8_eu_stride(cfg.K));
        } else {
            u8q_a = 0;
        }

        uint32_t q_one = align64(w_lanes * max_ng * 4u);
        q_a[0] = cur; cur += q_one;
        q_a[1] = cur; cur += q_one;

        dq_a = cur;
        dq_bytes_out = align64(w_lanes * bf16_eu_stride(cfg.K) * 2u);
        if (any_bias) {
            // Ensure dq_a (reused as FP32 bias scratch after mm2) holds at least 1 strip [min(tm,16), max_tn] F32
            uint32_t min_bias_scratch = align64(align_up(max_tn, kEuBytes / 4u) * 4u);
            dq_bytes_out = std::max(dq_bytes_out, min_bias_scratch);
        }
        cur += dq_bytes_out;

        if (decode_path) {
            yt_a = cur; cur += align64(w_lanes * kEuBytes);
            uint32_t y_one = align64(bf16_eu_stride(max_tn) * 2u);
            y_a[0] = cur; cur += y_one;
            y_a[1] = cur; cur += y_one;
        } else {
            yt_a = 0;
            uint32_t y_one = align64(x_lanes * bf16_eu_stride(max_tn) * 2u);
            y_a[0] = cur; cur += y_one;
            y_a[1] = cur; cur += y_one;
        }

        if (any_bias) {
            uint32_t b_one = align64(align_up(max_tn, kEuBytes / 4u) * 4u);
            b_a[0] = cur; cur += b_one;
            b_a[1] = cur; cur += b_one;
            if (!decode_path || tm > 1u) {
                b_bc_a = cur; cur += b_one; // [1, 16, 1, max_tn] occupies 1 lane-slice (same per-lane bytes!)
            } else {
                b_bc_a = 0;
            }
        } else {
            b_a[0] = b_a[1] = b_bc_a = 0;
        }
        return cur;
    };

    uint32_t chosen_tm = 0, chosen_max_tn = 0, peak_lmem = 0, dq_bytes = 0;
    uint32_t x_addr = 0, w_addr[2] = {0}, whi_addr[2] = {0}, u8q_addr = 0;
    uint32_t q_addr[2] = {0}, dq_addr = 0, yt_addr = 0, y_addr[2] = {0};
    uint32_t b_addr[2] = {0}, b_bc_addr = 0;

    uint32_t global_max_n = 0;
    uint32_t total_core_n = 0;
    for (const auto& m : metas) {
        global_max_n = std::max(global_max_n, m.max_core_n);
        total_core_n += m.max_core_n;
    }
    std::vector<uint32_t> tn_caps;
    if (decode_path) {
        // Keep >= ~10 tiles across all projections so prologue/epilogue bubble stays small
        uint32_t ideal_tn = align_up(div_up(total_core_n, 10u), kNpuNum);
        uint32_t max_cap = std::max<uint32_t>(128u, std::min<uint32_t>(320u, ideal_tn));
        for (uint32_t tc : {320u, 256u, 192u, 160u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            if (tc > max_cap) continue;
            uint32_t v = std::min(tc, align_up(global_max_n, kNpuNum));
            if (v > 0 && std::find(tn_caps.begin(), tn_caps.end(), v) == tn_caps.end()) {
                tn_caps.push_back(v);
            }
        }
    } else {
        for (uint32_t tc : {128u, 96u, 64u, 48u, 32u, 16u}) {
            uint32_t v = std::min(tc, align_up(global_max_n, kNpuNum));
            if (v > 0 && std::find(tn_caps.begin(), tn_caps.end(), v) == tn_caps.end()) {
                tn_caps.push_back(v);
            }
        }
    }
    if (tn_caps.empty()) tn_caps.push_back(std::max<uint32_t>(1u, global_max_n));

    for (uint32_t tm : tm_cands) {
        for (uint32_t max_tn : tn_caps) {
            uint32_t used = calc_unified_lmem(tm, max_tn, x_addr, w_addr, whi_addr,
                                              u8q_addr, q_addr, dq_addr, dq_bytes,
                                              yt_addr, y_addr, b_addr, b_bc_addr);
            if (used <= kLaneSize) {
                chosen_tm = tm;
                chosen_max_tn = max_tn;
                peak_lmem = used;
                break;
            }
        }
        if (chosen_tm > 0) break;
    }

    // Fallback to sequential single MatMuls if K itself doesn't fit in single-K LMEM
    if (chosen_tm == 0) {
        if (any_bias) {
            throw std::runtime_error("emit_dq2_multi_matmul_4core: fused bias requires single-K LMEM fit");
        }
        if (cfg.emit_barriers) cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
        uint32_t peak = 0;
        for (const auto& pr : cfg.projs) {
            Dq2MatMulConfig mm;
            mm.M = cfg.M; mm.K = cfg.K; mm.N = pr.N;
            mm.group_size = pr.group_size; mm.weight_bits = pr.weight_bits;
            mm.weight_signed = pr.weight_signed;
            mm.sym_zp_bf16 = pr.sym_zp_bf16;
            mm.tag_input = cfg.tag_input; mm.offset_input = cfg.offset_input;
            mm.tag_output = pr.tag_output; mm.offset_output = pr.offset_output;
            mm.tag_scale_zp = pr.tag_scale_zp; mm.offset_scale_zp = pr.offset_scale_zp;
            mm.tag_weight = pr.tag_weight; mm.offset_weight = pr.offset_weight;
            mm.offset_weight_hi = pr.offset_weight_hi;
            mm.patch_slot_id = pr.patch_slot_id;
            mm.allow_k_outer_resident_y = cfg.allow_k_outer_resident_y;
            mm.emit_barriers = false;
            peak = std::max(peak, emit_dq2_matmul_4core(cmd_buf, mm).peak_lmem_bytes_per_lane);
        }
        if (cfg.emit_barriers) cmd_buf.emit_all_cores_barrier(cfg.end_msg_id);
        return peak;
    }

    for (size_t p = 0; p < n_projs; ++p) {
        metas[p].tn = std::min(chosen_max_tn, metas[p].max_core_n);
        if (metas[p].tn == 0) metas[p].tn = 1u;
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
    }

    struct TileItem {
        size_t p;
        uint32_t local_n_off;
        uint32_t tn;
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);

        // Flatten all projections' N-tiles on core c into one continuous pipeline
        std::vector<TileItem> tiles;
        for (size_t p = 0; p < n_projs; ++p) {
            uint32_t n_len = metas[p].core_n_len[c];
            if (n_len == 0) continue;
            uint32_t tn_step = metas[p].tn;
            for (uint32_t off = 0; off < n_len; off += tn_step) {
                tiles.push_back({p, off, std::min(tn_step, n_len - off)});
            }
        }
        if (tiles.empty()) continue;

        for (uint32_t m_off = 0; m_off < cfg.M; m_off += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, cfg.M - m_off);

            // Load shared X[tm, K] ONCE for all projections!
            st.emit_dma_tensor(
                make_s2l_x(tm, cfg.K, cfg.K, cfg.tag_input, cfg.offset_input, m_off, 0, x_addr));

            auto load_tile = [&](size_t idx) {
                const auto& ti = tiles[idx];
                const auto& pr = cfg.projs[ti.p];
                const auto& pm = metas[ti.p];
                uint32_t buf = static_cast<uint32_t>(idx & 1u);
                uint32_t n_abs = pm.core_n_start[c] + ti.local_n_off;

                st.emit_dma_tensor(
                    make_s2l_weight(ti.tn, pm.K_p0, pm.K_p0,
                                    pr.tag_weight, pr.offset_weight,
                                    n_abs, 0, w_addr[buf]),
                    PatchRole::Weight, PatchRole::None, pr.patch_slot_id);
                if (pm.K_p1 > 0) {
                    st.emit_dma_tensor(
                        make_s2l_weight(ti.tn, pm.K_p1, pm.K_p1,
                                        pr.tag_weight, pm.plane1_off,
                                        n_abs, 0, whi_addr[buf]),
                        PatchRole::Weight, PatchRole::None, pr.patch_slot_id);
                }
                st.emit_dma_tensor(
                    make_s2l_scale_zp(ti.tn, pm.ng_total, pm.ng_total,
                                      pr.tag_scale_zp, pr.offset_scale_zp,
                                      n_abs, 0, q_addr[buf], pr.sym_zp_bf16),
                    PatchRole::ScaleZp, PatchRole::None, pr.patch_slot_id);
                if (pr.has_bias) {
                    st.emit_dma_tensor(
                        make_s2l_f32_bias(ti.tn, pr.tag_bias, pr.offset_bias, n_abs, b_addr[buf]),
                        PatchRole::Bias, PatchRole::None,
                        pr.bias_slot_id ? pr.bias_slot_id : pr.patch_slot_id);
                }
            };

            auto store_tile = [&](size_t idx) {
                const auto& ti = tiles[idx];
                const auto& pr = cfg.projs[ti.p];
                const auto& pm = metas[ti.p];
                uint32_t buf = static_cast<uint32_t>(idx & 1u);
                uint32_t n_abs = pm.core_n_start[c] + ti.local_n_off;

                st.emit_dma_tensor(
                    make_l2s_y(tm, ti.tn, pr.N, y_addr[buf],
                               pr.tag_output, pr.offset_output, m_off, n_abs),
                    PatchRole::None, PatchRole::Output, pr.patch_slot_id);
            };

            load_tile(0);
            for (size_t idx = 0; idx < tiles.size(); ++idx) {
                const auto& ti = tiles[idx];
                const auto& pr = cfg.projs[ti.p];
                uint32_t buf = static_cast<uint32_t>(idx & 1u);

                st.parallel_begin();
                if (idx + 1 < tiles.size()) load_tile(idx + 1);
                if (idx > 0) store_tile(idx - 1);

                emit_dequant_weight_tile(st, ti.tn, cfg.K, pr.group_size,
                                         pr.weight_bits, pr.weight_signed,
                                         w_addr[buf], whi_addr[buf],
                                         u8q_addr, q_addr[buf], dq_addr, pr.sym_zp_bf16, false,
                                         w5_layout_for_k(cfg.K));
                if (decode_path) {
                    st.emit_mm2(make_mm2_nt(ti.tn, cfg.K, tm, dq_addr, x_addr, yt_addr, false));
                    st.emit_cw_bc(make_wc_ts_2d(tm, ti.tn, yt_addr, y_addr[buf]));
                    if (pr.has_bias) {
                        // dq_addr is dead after mm2; reuse it for exact FP32 bias addition (M=1..16)!
                        emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, ti.tn, dq_addr, y_addr[buf]);
                        if (tm == 1u) {
                            emit_mm_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, ti.tn, dq_addr, dq_addr, b_addr[buf]);
                        } else {
                            emit_mm_lane_bcast_f32(st, ti.tn, b_bc_addr, b_addr[buf]);
                            emit_mm_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, ti.tn, dq_addr, dq_addr, b_bc_addr);
                        }
                        emit_mm_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, ti.tn, y_addr[buf], dq_addr);
                    }
                } else {
                    st.emit_mm2(make_mm2_nt(tm, cfg.K, ti.tn, x_addr, dq_addr, y_addr[buf], false));
                    if (pr.has_bias) {
                        emit_mm_lane_bcast_f32(st, ti.tn, b_bc_addr, b_addr[buf]);
                        const uint32_t f32_strip_bytes = align64(align_up(ti.tn, kEuBytes / 4u) * 4u);
                        const uint32_t max_slices = std::max<uint32_t>(1u, dq_bytes / f32_strip_bytes);
                        const uint32_t bias_tm = std::min<uint32_t>(tm, max_slices * kNpuNum);
                        const uint32_t bf_eu_bytes = bf16_eu_stride(ti.tn) * 2u;
                        for (uint32_t r0 = 0; r0 < tm; r0 += bias_tm) {
                            const uint32_t cur_r = std::min(bias_tm, tm - r0);
                            const uint32_t y_strip = y_addr[buf] + (r0 / kNpuNum) * bf_eu_bytes;
                            emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_r, ti.tn, dq_addr, y_strip);
                            emit_mm_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_r, ti.tn, dq_addr, dq_addr, b_bc_addr);
                            emit_mm_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_r, ti.tn, y_strip, dq_addr);
                        }
                    }
                }
                st.parallel_end();
            }
            store_tile(tiles.size() - 1);
        }
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.end_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// Generic Fused Dual-Projection + SwiGLU directly in LMEM
// ============================================================================

uint32_t emit_dq2_fused_swiglu_4core(MultiCoreCmdBuffer& cmd_buf,
                                     const Dq2FusedSwiGluConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.K == 0 || cfg.N == 0 || (cfg.N % (num_cores * kNpuNum)) != 0) {
        throw std::invalid_argument("Dq2FusedSwiGluConfig: M>0, K>0, N multiple of (num_cores*16) required");
    }
    {
        Dq2MatMulConfig c1;
        c1.M = cfg.M; c1.K = cfg.K; c1.N = cfg.N;
        c1.group_size = cfg.group_size;
        if (cfg.gate_bits == 16u) {
            if ((cfg.K % 16u) != 0) throw std::invalid_argument("Dq2FusedSwiGluConfig: BF16 gate K must be multiple of 16");
        } else {
            c1.weight_bits = cfg.gate_bits;
            validate_config(c1);
        }
        if (cfg.up_bits == 16u) {
            if ((cfg.K % 16u) != 0) throw std::invalid_argument("Dq2FusedSwiGluConfig: BF16 up K must be multiple of 16");
        } else {
            c1.weight_bits = cfg.up_bits;
            validate_config(c1);
        }
    }

    const bool decode_path = (cfg.M <= kNpuNum);
    uint32_t core_n_start[kCoreNum] = {0}, core_n_len[kCoreNum] = {0};
    partition_n_cores(cfg.N, num_cores, core_n_start, core_n_len);
    const uint32_t max_core_n = *std::max_element(core_n_len, core_n_len + num_cores);

    const uint32_t gate_p0 = (cfg.gate_bits == 16u) ? (cfg.K * 2u) : plane0_k_bytes_for(cfg.K, cfg.gate_bits);
    const uint32_t gate_p1 = (cfg.gate_bits == 16u) ? 0u : plane1_k_bytes_for(cfg.K, cfg.gate_bits);
    const uint32_t up_p0 = (cfg.up_bits == 16u) ? (cfg.K * 2u) : plane0_k_bytes_for(cfg.K, cfg.up_bits);
    const uint32_t up_p1 = (cfg.up_bits == 16u) ? 0u : plane1_k_bytes_for(cfg.K, cfg.up_bits);
    const uint32_t max_p0 = std::max(gate_p0, up_p0);
    const uint32_t max_p1 = std::max(gate_p1, up_p1);
    const bool any_split = (max_p1 > 0);
    const bool any_mxfp4 = is_mxfp4_weight(cfg.gate_bits, cfg.gate_sym_zp_bf16) ||
                           is_mxfp4_weight(cfg.up_bits, cfg.up_sym_zp_bf16);
    const uint32_t ng_total = cfg.K / cfg.group_size;
    const uint64_t gate_p1_off = cfg.offset_gate_w_hi
                                     ? cfg.offset_gate_w_hi
                                     : (cfg.offset_gate_w + static_cast<uint64_t>(cfg.N) * gate_p0);
    const uint64_t up_p1_off = cfg.offset_up_w_hi
                                   ? cfg.offset_up_w_hi
                                   : (cfg.offset_up_w + static_cast<uint64_t>(cfg.N) * up_p0);
    const uint32_t out_n_stride = (cfg.out_n_stride > 0) ? cfg.out_n_stride : cfg.N;

    // Plan (tm, tn, sw_tm) so entire fused tile fits in 256 KiB/lane.
    // SwiGLU FP32 scratch (5 x [sw_tm, tn] FP32) aliases dq_addr (dead once up sMM2 finishes)!
    std::vector<uint32_t> tm_cands;
    if (decode_path) {
        tm_cands.push_back(cfg.M);
    } else {
        for (uint32_t c : {512u, 256u, 128u, 64u, 32u, 16u, 8u, 1u}) {
            uint32_t v = std::min(cfg.M, c);
            if (v > 0 && std::find(tm_cands.begin(), tm_cands.end(), v) == tm_cands.end()) {
                tm_cands.push_back(v);
            }
        }
    }
    std::vector<uint32_t> tn_cands;
    const std::vector<uint32_t> tn_order =
        decode_path ? std::vector<uint32_t>{256u, 288u, 192u, 160u, 128u, 96u, 64u, 48u, 32u, 16u}
                    : std::vector<uint32_t>{128u, 96u, 64u, 48u, 32u, 16u};
    for (uint32_t t : tn_order) {
        uint32_t v = std::min(t, max_core_n);
        if ((v % kNpuNum) == 0 && (max_core_n % v) == 0 &&
            std::find(tn_cands.begin(), tn_cands.end(), v) == tn_cands.end()) {
            tn_cands.push_back(v);
        }
    }
    for (uint32_t t : tn_order) {
        uint32_t v = std::min(t, max_core_n);
        if (v > 0 && std::find(tn_cands.begin(), tn_cands.end(), v) == tn_cands.end()) {
            tn_cands.push_back(v);
        }
    }

    // With long rows and many stripes, wider transfers amortize the
    // descriptor cost even when the last N stripe is short.
    if (num_cores == 4 && !cfg.weight_per_core_sliced && !cfg.input_rows && cfg.K > 4096 && max_core_n >= 2048)
        std::sort(tn_cands.rbegin(), tn_cands.rend());

    struct SwLmem {
        uint32_t x_addr = 0;
        uint32_t w_addr[2] = {0, 0};
        uint32_t whi_addr[2] = {0, 0};
        uint32_t u8q_addr = 0;
        uint32_t q_addr[2] = {0, 0};
        uint32_t dq_and_sw_addr = 0; // Aliases dq_addr and 5 FP32 SwiGLU buffers!
        uint32_t sw_f32_stride = 0;
        uint32_t gate_bf_addr = 0;
        uint32_t up_bf_addr = 0;
        uint32_t yt_addr = 0;
        uint32_t y_out_addr[2] = {0, 0};
        uint32_t g_bias_addr[2] = {0, 0};
        uint32_t u_bias_addr = 0;
        uint32_t g_bias_bc_addr = 0;
        uint32_t u_bias_bc_addr = 0;
        uint32_t total_bytes = 0;
    };

    auto build_sw_lmem = [&](uint32_t tm, uint32_t tn, uint32_t sw_tm) -> SwLmem {
        SwLmem l;
        uint32_t cur = 0;
        const uint32_t x_lanes = div_up(tm, kNpuNum);
        const uint32_t w_lanes = div_up(tn, kNpuNum);
        const uint32_t sw_lanes = div_up(sw_tm, kNpuNum);

        l.x_addr = cur;
        cur += align64(x_lanes * bf16_eu_stride(cfg.K) * 2u);

        uint32_t w_one = align64(w_lanes * u8_eu_stride(max_p0));
        l.w_addr[0] = cur; cur += w_one;
        l.w_addr[1] = cur; cur += w_one;

        if (any_split) {
            uint32_t whi_one = align64(w_lanes * u8_eu_stride(max_p1));
            l.whi_addr[0] = cur; cur += whi_one;
            l.whi_addr[1] = cur; cur += whi_one;
        }
        if (any_split || any_mxfp4) {
            l.u8q_addr = cur; cur += align64(w_lanes * u8_eu_stride(cfg.K));
        }

        uint32_t q_one = align64(w_lanes * ng_total * 4u);
        l.q_addr[0] = cur; cur += q_one;
        l.q_addr[1] = cur; cur += q_one;

        uint32_t dq_bytes = align64(w_lanes * bf16_eu_stride(cfg.K) * 2u);
        uint32_t f32_one = decode_path
                               ? align64(w_lanes * align_up(tm, kEuBytes / 4u) * 4u)
                               : align64(sw_lanes * align_up(tn, kEuBytes / 4u) * 4u);
        l.sw_f32_stride = f32_one;
        // Widen up after activation consumes tmp0. Silu, SwigluOai and GeluTanh use 5 buffers; GeluErf uses 6.
        const uint32_t sw_bufs = (cfg.act == GluAct::GeluErf) ? 6u : 5u;
        uint32_t sw_bytes = sw_bufs * f32_one;
        l.dq_and_sw_addr = cur;
        cur += std::max(dq_bytes, sw_bytes);

        if (decode_path) {
            // Keep gate_t and up_t in transposed [tn, tm] BF16 for 64-lane SwiGLU,
            // then emit ONE single WcTs into y_out[tm, tn]!
            const uint32_t yt_one = align64(w_lanes * kEuBytes);
            l.gate_bf_addr = cur; cur += yt_one;
            l.up_bf_addr = cur; cur += yt_one;
            l.yt_addr = l.gate_bf_addr;
            uint32_t y_one = align64(bf16_eu_stride(tn) * 2u);
            l.y_out_addr[0] = cur; cur += y_one;
            l.y_out_addr[1] = cur; cur += y_one;
            const uint32_t b_col_bytes = align64(w_lanes * kEuBytes);
            if (cfg.has_gate_bias) {
                l.g_bias_addr[0] = cur; cur += b_col_bytes;
                l.g_bias_addr[1] = cur; cur += b_col_bytes;
            }
            if (cfg.has_up_bias) {
                l.u_bias_addr = cur; cur += b_col_bytes;
            }
        } else {
            uint32_t y_one = align64(x_lanes * bf16_eu_stride(tn) * 2u);
            l.gate_bf_addr = cur; cur += y_one;
            l.up_bf_addr = cur; cur += y_one;
            // Store the previous result during the gate phase, then
            // overwrite up in place after both inputs have been widened.
            // The phase fence keeps every store ahead of the next up MM.
            l.y_out_addr[0] = l.y_out_addr[1] = l.up_bf_addr;
            const uint32_t b_row_bytes = align64(align_up(tn, kEuBytes / 4u) * 4u);
            if (cfg.has_gate_bias) {
                l.g_bias_addr[0] = cur; cur += b_row_bytes;
                l.g_bias_addr[1] = cur; cur += b_row_bytes;
                l.g_bias_bc_addr = cur; cur += b_row_bytes;
            }
            if (cfg.has_up_bias) {
                l.u_bias_addr = cur; cur += b_row_bytes;
                l.u_bias_bc_addr = cur; cur += b_row_bytes;
            }
        }
        l.total_bytes = cur;
        return l;
    };

    uint32_t chosen_tm = 0, chosen_tn = 0, chosen_sw_tm = 0;
    SwLmem lmem;
    for (uint32_t tm : tm_cands) {
        for (uint32_t tn : tn_cands) {
            // Prefer fewer sigmoid slices without reducing the MM tile.
            for (uint32_t cand_sw : {tm, std::min(tm, 256u), std::min(tm, 192u),
                                     std::min(tm, 128u), std::min(tm, 64u),
                                     std::min(tm, 32u), std::min(tm, 16u)}) {
                if (cand_sw == 0) continue;
                if (tm > kNpuNum && (cand_sw % kNpuNum) != 0) continue;
                SwLmem cand = build_sw_lmem(tm, tn, cand_sw);
                if (cand.total_bytes <= kLaneSize) {
                    chosen_tm = tm;
                    chosen_tn = tn;
                    chosen_sw_tm = cand_sw;
                    lmem = cand;
                    break;
                }
            }
            if (chosen_tm > 0) break;
        }
        if (chosen_tm > 0) break;
    }

    if (chosen_tm == 0) {
        throw std::runtime_error("emit_dq2_fused_swiglu_4core: K too large for single-K LMEM tiling");
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
    }

    const uint32_t gate_f = lmem.dq_and_sw_addr;
    const uint32_t up_f = gate_f + lmem.sw_f32_stride;
    const uint32_t tmp0 = up_f;
    const uint32_t tmp1 = tmp0 + lmem.sw_f32_stride;
    const uint32_t tmp2 = tmp1 + lmem.sw_f32_stride;
    const uint32_t sig_f = tmp2 + lmem.sw_f32_stride;
    const uint32_t tmp4 = sig_f + lmem.sw_f32_stride;

    auto emit_glu_tile = [&](CoreCmdStream& st, uint32_t c_dim, uint32_t w_dim,
                             uint32_t g_bf, uint32_t u_bf, uint32_t o_bf,
                             uint32_t g_bias, uint32_t u_bias) {
        auto add_bias = [&](uint32_t dst_f, uint32_t bias_a) {
            if (!bias_a) return;
            if (decode_path) {
                if (w_dim == 1u) {
                    emit_mm_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, c_dim, 1u, dst_f, dst_f, bias_a);
                } else {
                    emit_mm_ar_bcast_w(st, ArEuType::Add, TiuPrec::Fp32, c_dim, w_dim, dst_f, dst_f, bias_a);
                }
            } else {
                emit_mm_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, c_dim, w_dim, dst_f, dst_f, bias_a);
            }
        };
        emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, c_dim, w_dim, gate_f, g_bf);
        add_bias(gate_f, g_bias);
        if (cfg.act == GluAct::GeluTanh) {
            emit_lmem_fp32_gelu_tanh(st, c_dim, w_dim, gate_f, sig_f, tmp0, tmp1, tmp2, sig_f);
            emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, c_dim, w_dim, up_f, u_bf);
            add_bias(up_f, u_bias);
            detail::multiply_to_bf16(st, c_dim, w_dim, o_bf, sig_f, up_f);
        } else if (cfg.act == GluAct::GeluErf) {
            emit_lmem_fp32_gelu_erf(st, c_dim, w_dim, gate_f, gate_f, tmp0, tmp1, tmp2, sig_f, tmp4);
            emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, c_dim, w_dim, up_f, u_bf);
            add_bias(up_f, u_bias);
            detail::multiply_to_bf16(st, c_dim, w_dim, o_bf, gate_f, up_f);
        } else if (cfg.act == GluAct::SwigluOai) {
            uint32_t lim_u = 0, alpha_u = 0, one_u = 0;
            const float lim = cfg.glu_limit;
            const float alpha = cfg.glu_alpha;
            const float one = 1.0f;
            std::memcpy(&lim_u, &lim, sizeof(lim_u));
            std::memcpy(&alpha_u, &alpha, sizeof(alpha_u));
            std::memcpy(&one_u, &one, sizeof(one_u));
            emit_mm_ar_const(st, ArEuType::Min, TiuPrec::Fp32, c_dim, w_dim, gate_f, gate_f, lim_u);
            emit_mm_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c_dim, w_dim, sig_f, gate_f, alpha_u);
            emit_lmem_fp32_sigmoid(st, c_dim, w_dim, sig_f, sig_f, tmp0, tmp1, tmp2, sig_f);
            emit_mm_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c_dim, w_dim, gate_f, gate_f, sig_f);
            emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, c_dim, w_dim, up_f, u_bf);
            add_bias(up_f, u_bias);
            emit_mm_ar_clamp_f32(st, c_dim, w_dim, up_f, up_f, -lim, lim);
            emit_mm_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c_dim, w_dim, up_f, up_f, one_u);
            detail::multiply_to_bf16(st, c_dim, w_dim, o_bf, gate_f, up_f);
        } else if (cfg.act == GluAct::ReluSqr) {
            emit_mm_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c_dim, w_dim, gate_f, gate_f, 0u);
            emit_mm_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c_dim, w_dim, gate_f, gate_f, gate_f);
            emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, c_dim, w_dim, up_f, u_bf);
            add_bias(up_f, u_bias);
            detail::multiply_to_bf16(st, c_dim, w_dim, o_bf, gate_f, up_f);
        } else {
            emit_lmem_fp32_sigmoid(st, c_dim, w_dim, gate_f, sig_f, tmp0, tmp1, tmp2, sig_f);
            emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, c_dim, w_dim, up_f, u_bf);
            add_bias(up_f, u_bias);
            emit_mm_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c_dim, w_dim, gate_f, gate_f, sig_f);
            detail::multiply_to_bf16(st, c_dim, w_dim, o_bf, gate_f, up_f);
        }
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);
        const uint32_t n_base = core_n_start[c];
        const uint32_t n_len = core_n_len[c];
        if (n_len == 0) continue;
        const uint32_t num_n_tiles = div_up(n_len, chosen_tn);
        const uint64_t core_gw = cfg.offset_gate_w + (cfg.weight_per_core_sliced ? c * cfg.gate_w_core_stride : 0ULL);
        const uint64_t core_gwhi = gate_p1_off + (cfg.weight_per_core_sliced ? c * cfg.gate_whi_core_stride : 0ULL);
        const uint64_t core_gq = cfg.offset_gate_q + (cfg.weight_per_core_sliced ? c * cfg.gate_q_core_stride : 0ULL);
        const uint64_t core_uw = cfg.offset_up_w + (cfg.weight_per_core_sliced ? c * cfg.up_w_core_stride : 0ULL);
        const uint64_t core_uwhi = up_p1_off + (cfg.weight_per_core_sliced ? c * cfg.up_whi_core_stride : 0ULL);
        const uint64_t core_uq = cfg.offset_up_q + (cfg.weight_per_core_sliced ? c * cfg.up_q_core_stride : 0ULL);
        const uint32_t w_n_base = cfg.weight_per_core_sliced ? 0u : n_base;

        for (uint32_t m_off = 0; m_off < cfg.M; m_off += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, cfg.M - m_off);

            // Load X[tm, K] ONCE for both gate and up across all N-tiles!
            if (cfg.input_rows) {
                st.emit_dma_gather(detail::indexed_bf16_rows(tm, cfg.K, cfg.input_rows, cfg.tag_input,
                    cfg.offset_input, cfg.offset_input_indices + uint64_t(m_off) * 4, lmem.x_addr));
            } else {
                st.emit_dma_tensor(
                    make_s2l_x(tm, cfg.K, cfg.K, cfg.tag_input, cfg.offset_input, m_off, 0, lmem.x_addr));
            }

            const uint32_t g_lm = cfg.gate_lane_major_slice_n;
            const uint32_t u_lm = cfg.up_lane_major_slice_n;
            auto load_gate = [&](uint32_t t_idx) {
                uint32_t local_n = t_idx * chosen_tn;
                uint32_t tn = std::min(chosen_tn, n_len - local_n);
                st.emit_dma_tensor(
                    g_lm ? make_s2l_weight_lane_major(tn, g_lm, gate_p0, cfg.tag_weight, core_gw,
                                                      w_n_base + local_n, lmem.w_addr[0])
                         : make_s2l_weight(tn, gate_p0, gate_p0, cfg.tag_weight, core_gw,
                                           w_n_base + local_n, 0, lmem.w_addr[0]),
                    PatchRole::Weight, PatchRole::None, cfg.slot_gate);
                if (gate_p1 > 0) {
                    st.emit_dma_tensor(
                        (g_lm && (gate_p1 % kEuBytes) == 0)
                            ? make_s2l_weight_lane_major(tn, g_lm, gate_p1, cfg.tag_weight, core_gwhi,
                                                         w_n_base + local_n, lmem.whi_addr[0])
                            : make_s2l_weight(tn, gate_p1, gate_p1, cfg.tag_weight, core_gwhi,
                                              w_n_base + local_n, 0, lmem.whi_addr[0]),
                        PatchRole::Weight, PatchRole::None, cfg.slot_gate);
                }
                if (cfg.gate_bits != 16u) {
                    st.emit_dma_tensor(
                        g_lm ? make_s2l_scale_zp_lane_major(tn, g_lm, ng_total, cfg.tag_scale_zp, core_gq,
                                                            w_n_base + local_n, lmem.q_addr[0], cfg.gate_sym_zp_bf16)
                             : make_s2l_scale_zp(tn, ng_total, ng_total, cfg.tag_scale_zp, core_gq,
                                                 w_n_base + local_n, 0, lmem.q_addr[0], cfg.gate_sym_zp_bf16),
                        PatchRole::ScaleZp, PatchRole::None, cfg.slot_gate);
                }
                if (cfg.has_gate_bias) {
                    const uint32_t gb_dst = lmem.g_bias_addr[t_idx & 1u];
                    st.emit_dma_tensor(
                        decode_path ? make_s2l_f32_bias_col(tn, cfg.tag_bias, cfg.offset_gate_bias, n_base + local_n, gb_dst)
                                    : make_s2l_f32_bias(tn, cfg.tag_bias, cfg.offset_gate_bias, n_base + local_n, gb_dst),
                        PatchRole::Bias, PatchRole::None, cfg.slot_gate);
                }
            };

            const uint8_t tag_up_w = cfg.tag_up_weight ? cfg.tag_up_weight : cfg.tag_weight;
            const uint8_t tag_up_q = cfg.tag_up_scale_zp ? cfg.tag_up_scale_zp : cfg.tag_scale_zp;
            auto load_up = [&](uint32_t t_idx) {
                uint32_t local_n = t_idx * chosen_tn;
                uint32_t tn = std::min(chosen_tn, n_len - local_n);
                st.emit_dma_tensor(
                    u_lm ? make_s2l_weight_lane_major(tn, u_lm, up_p0, tag_up_w, core_uw,
                                                      w_n_base + local_n, lmem.w_addr[1])
                         : make_s2l_weight(tn, up_p0, up_p0, tag_up_w, core_uw,
                                           w_n_base + local_n, 0, lmem.w_addr[1]),
                    PatchRole::Weight, PatchRole::None, cfg.slot_up);
                if (up_p1 > 0) {
                    st.emit_dma_tensor(
                        (u_lm && (up_p1 % kEuBytes) == 0)
                            ? make_s2l_weight_lane_major(tn, u_lm, up_p1, tag_up_w, core_uwhi,
                                                         w_n_base + local_n, lmem.whi_addr[1])
                            : make_s2l_weight(tn, up_p1, up_p1, tag_up_w, core_uwhi,
                                              w_n_base + local_n, 0, lmem.whi_addr[1]),
                        PatchRole::Weight, PatchRole::None, cfg.slot_up);
                }
                if (cfg.up_bits != 16u) {
                    st.emit_dma_tensor(
                        u_lm ? make_s2l_scale_zp_lane_major(tn, u_lm, ng_total, tag_up_q, core_uq,
                                                            w_n_base + local_n, lmem.q_addr[1], cfg.up_sym_zp_bf16)
                             : make_s2l_scale_zp(tn, ng_total, ng_total, tag_up_q, core_uq,
                                                 w_n_base + local_n, 0, lmem.q_addr[1], cfg.up_sym_zp_bf16),
                        PatchRole::ScaleZp, PatchRole::None, cfg.slot_up);
                }
                if (cfg.has_up_bias) {
                    st.emit_dma_tensor(
                        decode_path ? make_s2l_f32_bias_col(tn, cfg.tag_bias, cfg.offset_up_bias, n_base + local_n, lmem.u_bias_addr)
                                    : make_s2l_f32_bias(tn, cfg.tag_bias, cfg.offset_up_bias, n_base + local_n, lmem.u_bias_addr),
                        PatchRole::Bias, PatchRole::None, cfg.slot_up);
                }
            };

            auto store_out = [&](uint32_t t_idx) {
                uint32_t local_n = t_idx * chosen_tn;
                uint32_t tn = std::min(chosen_tn, n_len - local_n);
                st.emit_dma_tensor(
                    make_l2s_y(tm, tn, out_n_stride, lmem.y_out_addr[t_idx & 1u],
                               cfg.tag_output, cfg.offset_output, m_off, cfg.out_n_offset + n_base + local_n));
            };

            // Prologue: prefetch W_gate(0) into buf 0
            load_gate(0);

            for (uint32_t t = 0; t < num_n_tiles; ++t) {
                const uint32_t local_n = t * chosen_tn;
                const uint32_t tn = std::min(chosen_tn, n_len - local_n);
                const uint32_t out_slot = t & 1u;

                // Phase A: compute gate(t) from buf 0 || prefetch W_up(t) into buf 1 + store out(t-1)
                st.parallel_begin();
                load_up(t);
                if (t > 0) store_out(t - 1);

                const uint32_t gate_w_mm = (cfg.gate_bits == 16u) ? lmem.w_addr[0] : lmem.dq_and_sw_addr;
                if (cfg.gate_bits != 16u) {
                    emit_dequant_weight_tile(st, tn, cfg.K, cfg.group_size,
                                             cfg.gate_bits, cfg.weight_signed,
                                             lmem.w_addr[0], lmem.whi_addr[0],
                                             lmem.u8q_addr, lmem.q_addr[0], lmem.dq_and_sw_addr,
                                             cfg.gate_sym_zp_bf16, false,
                                             w5_layout_for_k(cfg.K));
                }
                if (decode_path) {
                    st.emit_mm2(make_mm2_nt(tn, cfg.K, tm, gate_w_mm, lmem.x_addr,
                                            lmem.gate_bf_addr, false));
                } else {
                    st.emit_mm2(make_mm2_nt(tm, cfg.K, tn, lmem.x_addr, gate_w_mm,
                                            lmem.gate_bf_addr, false));
                }
                st.parallel_end();

                // Phase B: compute up(t) from buf 1 + in-LMEM FP32 SwiGLU -> y_out[out_slot]
                //       || prefetch W_gate(t+1) into buf 0
                st.parallel_begin();
                if (t + 1 < num_n_tiles) load_gate(t + 1);

                const uint32_t up_w_mm = (cfg.up_bits == 16u) ? lmem.w_addr[1] : lmem.dq_and_sw_addr;
                if (cfg.up_bits != 16u) {
                    emit_dequant_weight_tile(st, tn, cfg.K, cfg.group_size,
                                             cfg.up_bits, cfg.weight_signed,
                                             lmem.w_addr[1], lmem.whi_addr[1],
                                             lmem.u8q_addr, lmem.q_addr[1], lmem.dq_and_sw_addr,
                                             cfg.up_sym_zp_bf16, false,
                                             w5_layout_for_k(cfg.K));
                }
                if (decode_path) {
                    st.emit_mm2(make_mm2_nt(tn, cfg.K, tm, up_w_mm, lmem.x_addr,
                                            lmem.up_bf_addr, false));
                    // 64-lane in-LMEM FP32 GLU directly on [tn, tm], followed by 1 single WcTs!
                    emit_glu_tile(st, tn, tm, lmem.gate_bf_addr, lmem.up_bf_addr, lmem.gate_bf_addr,
                                  cfg.has_gate_bias ? lmem.g_bias_addr[out_slot] : 0u,
                                  cfg.has_up_bias ? lmem.u_bias_addr : 0u);
                    st.emit_cw_bc(make_wc_ts_2d(tm, tn, lmem.gate_bf_addr, lmem.y_out_addr[out_slot]));
                } else {
                    st.emit_mm2(make_mm2_nt(tm, cfg.K, tn, lmem.x_addr, up_w_mm,
                                            lmem.up_bf_addr, false));
                    if (cfg.has_gate_bias) {
                        emit_mm_lane_bcast_f32(st, tn, lmem.g_bias_bc_addr, lmem.g_bias_addr[out_slot]);
                    }
                    if (cfg.has_up_bias) {
                        emit_mm_lane_bcast_f32(st, tn, lmem.u_bias_bc_addr, lmem.u_bias_addr);
                    }

                    // In-LMEM FP32 GLU: out = act(gate) * up (exact parity with emit_swiglu_4core!)
                    const uint32_t tn_eu_bytes = bf16_eu_stride(tn) * 2u;
                    for (uint32_t r0 = 0; r0 < tm; r0 += chosen_sw_tm) {
                        const uint32_t cur_r = std::min(chosen_sw_tm, tm - r0);
                        const uint32_t slice_off = (r0 / kNpuNum) * tn_eu_bytes;
                        const uint32_t g_bf = lmem.gate_bf_addr + slice_off;
                        const uint32_t u_bf = lmem.up_bf_addr + slice_off;
                        const uint32_t o_bf = lmem.y_out_addr[out_slot] + slice_off;

                        emit_glu_tile(st, cur_r, tn, g_bf, u_bf, o_bf,
                                      cfg.has_gate_bias ? lmem.g_bias_bc_addr : 0u,
                                      cfg.has_up_bias ? lmem.u_bias_bc_addr : 0u);
                    }
                }
                st.parallel_end();
            }

            // Epilogue: store final N-tile
            store_out(num_n_tiles - 1);
        }
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.end_msg_id);
    }
    return lmem.total_bytes;
}

// ============================================================================
// Generic 4-Core BF16 Dense MatMul (+ Optional Bias, GELU(tanh/erf), Residual)
// ============================================================================

uint32_t emit_bf16_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                const Bf16MatMulConfig& cfg) {
    if (cfg.M == 0 || cfg.K == 0 || cfg.N == 0 || (cfg.K % 16u) != 0) {
        throw std::invalid_argument("Bf16MatMulConfig: M,N>0 and K must be a multiple of 16");
    }

    const uint32_t num_cores = cmd_buf.num_cores();
    const bool has_post = cfg.has_bias || cfg.has_out_clamp || cfg.post_act != MatMulPostAct::None || cfg.fuse_residual;
    const bool decode_path = (cfg.M == 1u) || (cfg.M <= kNpuNum && !has_post);
    const uint32_t rows = cfg.rows_per_item ? cfg.rows_per_item : cfg.M;
    if (cfg.repeat_input && (cfg.K % 32 || cfg.K > UINT16_MAX))
        throw std::invalid_argument("Bf16MatMulConfig: invalid repeated input width");
    if (cfg.M % rows || (rows < cfg.M && (rows == 1 || (!has_post && rows <= kNpuNum)))) {
        throw std::invalid_argument("Bf16MatMulConfig: invalid packed prefill shape");
    }
    const bool use_shard_m = cfg.shard_m && num_cores > 1u && !decode_path && rows == cfg.M && cfg.M >= num_cores;
    uint32_t core_n_start[kCoreNum] = {0}, core_n_len[kCoreNum] = {0};
    uint32_t core_m_start[kCoreNum] = {0}, core_m_len[kCoreNum] = {0};
    if (use_shard_m) {
        uint32_t explicit_sum = 0;
        for (uint32_t c = 0; c < num_cores; ++c) explicit_sum += cfg.core_m_rows[c];
        if (explicit_sum == cfg.M) {
            uint32_t pos = 0;
            for (uint32_t c = 0; c < num_cores; ++c) {
                core_m_start[c] = pos;
                core_m_len[c] = cfg.core_m_rows[c];
                pos += cfg.core_m_rows[c];
            }
        } else {
            uint32_t base = cfg.M / num_cores;
            uint32_t rem = cfg.M % num_cores;
            uint32_t pos = 0;
            for (uint32_t c = 0; c < num_cores; ++c) {
                core_m_start[c] = pos;
                core_m_len[c] = base + (c < rem ? 1u : 0u);
                pos += core_m_len[c];
            }
        }
        for (uint32_t c = 0; c < num_cores; ++c) {
            core_n_start[c] = 0;
            core_n_len[c] = cfg.N;
        }
    } else {
        partition_n_cores(cfg.N, num_cores, core_n_start, core_n_len);
        for (uint32_t c = 0; c < num_cores; ++c) {
            core_m_start[c] = 0;
            core_m_len[c] = cfg.M;
        }
    }
    const uint32_t max_core_n = *std::max_element(core_n_len, core_n_len + num_cores);
    const uint32_t max_core_m = *std::max_element(core_m_len, core_m_len + num_cores);
    const uint32_t plan_rows = use_shard_m ? max_core_m : rows;

    struct Bf16Lmem {
        uint32_t x_addr = 0;
        uint32_t w_addr[2] = {0, 0};
        uint32_t yt_addr = 0;
        uint32_t y_f32_addr = 0;
        uint32_t y_out_addr[2] = {0, 0};
        uint32_t y_all_base = 0;
        uint32_t y_all_stride = 0;
        uint32_t y_part_addr = 0;
        uint32_t bias0_addr = 0;
        uint32_t bias_bc_addr = 0;
        uint32_t res_bf_addr = 0;
        uint32_t in_clamp_f32 = 0;
        uint32_t post_f32_base = 0; // up to 6 FP32 strip buffers
        uint32_t post_f32_stride = 0;
        uint32_t total_bytes = 0;
    };

    auto make_s2l_bf16_w = [&](uint32_t tn, uint32_t tk, uint32_t K,
                               uint32_t n_abs, uint32_t k_off, uint32_t dst_lmem) {
        uint32_t tk_eu = bf16_eu_stride(tk);
        DmaTensorDesc d;
        d.stride_enable = 1;
        d.src_data_format = DmaFormat::Bf16;
        d.src_nsize = 1;
        d.src_csize = static_cast<uint16_t>(tn);
        d.src_hsize = 1;
        d.src_wsize = static_cast<uint16_t>(tk);
        d.src_nstride = tn * K;
        d.src_cstride = K;
        d.src_hstride = K;
        d.src_wstride = 1;

        d.dst_nsize = 1;
        d.dst_csize = static_cast<uint16_t>(tn);
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(tk);
        d.dst_nstride = div_up(tn, kNpuNum) * tk_eu;
        d.dst_cstride = tk_eu;
        d.dst_hstride = tk_eu;
        d.dst_wstride = 1;

        uint64_t byte_off = (static_cast<uint64_t>(n_abs) * K + k_off) * 2ULL;
        d.src_addr = make_tagged_addr(cfg.tag_weight, cfg.offset_weight + byte_off);
        d.dst_addr = make_lmem_dma_addr(dst_lmem);
        return d;
    };

    auto make_s2l_bias = [&](uint32_t tn, uint32_t n_abs, uint32_t dst_lmem) {
        uint32_t w_eu = align_up(tn, kEuBytes / 4u);
        DmaTensorDesc d;
        d.stride_enable = 1;
        d.src_data_format = DmaFormat::Fp32;
        d.src_nsize = 1; d.src_csize = 1; d.src_hsize = 1; d.src_wsize = static_cast<uint16_t>(tn);
        d.src_nstride = tn; d.src_cstride = tn; d.src_hstride = tn; d.src_wstride = 1;
        d.dst_nsize = 1; d.dst_csize = 1; d.dst_hsize = 1; d.dst_wsize = static_cast<uint16_t>(tn);
        d.dst_nstride = w_eu; d.dst_cstride = w_eu; d.dst_hstride = w_eu; d.dst_wstride = 1;
        d.src_addr = make_tagged_addr(cfg.tag_bias, cfg.offset_bias + static_cast<uint64_t>(n_abs) * 4ULL);
        d.dst_addr = make_lmem_dma_addr(dst_lmem);
        return d;
    };

    auto build_bf16_lmem = [&](uint32_t tm, uint32_t tk, uint32_t tn,
                               uint32_t post_tm, bool k_outer) -> Bf16Lmem {
        Bf16Lmem l;
        uint32_t cur = 0;
        const uint32_t x_lanes = div_up(tm, kNpuNum);
        const uint32_t w_lanes = div_up(tn, kNpuNum);
        const uint32_t p_lanes = div_up(post_tm, kNpuNum);

        l.x_addr = cur;
        cur += align64(x_lanes * bf16_eu_stride(tk) * 2u);

        uint32_t w_one = align64(w_lanes * bf16_eu_stride(tk) * 2u);
        l.w_addr[0] = cur; cur += w_one;
        l.w_addr[1] = cur; cur += w_one;

        const uint32_t tn_f32_eu = align_up(tn, kEuBytes / 4u);
        if (k_outer) {
            // Keep K-outer partial sums in FP32 to match PyTorch FP32 GEMM accumulation!
            uint32_t num_n_tiles = div_up(max_core_n, tn);
            uint32_t y_f32_one = align64(x_lanes * tn_f32_eu * 4u);
            uint32_t y_bf_one = align64(x_lanes * bf16_eu_stride(tn) * 2u);
            l.y_all_base = cur;
            l.y_all_stride = y_f32_one;
            cur += num_n_tiles * y_f32_one;
            l.y_part_addr = cur;
            cur += y_f32_one;
            l.y_out_addr[0] = cur;
            cur += y_bf_one;
        } else if (decode_path) {
            l.yt_addr = cur; cur += align64(w_lanes * kEuBytes);
            uint32_t y_one = align64(bf16_eu_stride(tn) * 2u);
            l.y_out_addr[0] = cur; cur += y_one;
            l.y_out_addr[1] = cur; cur += y_one;
        } else {
            if (has_post) {
                // Keep single-K MatMul output in FP32 before bias + GELU + residual add!
                l.y_f32_addr = cur;
                cur += align64(x_lanes * tn_f32_eu * 4u);
            }
            uint32_t y_one = align64(x_lanes * bf16_eu_stride(tn) * 2u);
            l.y_out_addr[0] = cur; cur += y_one;
            l.y_out_addr[1] = cur; cur += y_one;
        }

        if (cfg.has_in_clamp) {
            l.in_clamp_f32 = cur;
            cur += align64(align_up(tk, kEuBytes / 4u) * 4u);
        }
        if (has_post) {
            if (cfg.has_bias) {
                uint32_t b_eu = align_up(tn, kEuBytes / 4u);
                l.bias0_addr = cur; cur += align64(b_eu * 4u);
                l.bias_bc_addr = cur; cur += align64(b_eu * 4u); // 16 lanes = 1 slice/lane
            }
            if (cfg.fuse_residual) {
                l.res_bf_addr = cur;
                cur += align64(p_lanes * bf16_eu_stride(tn) * 2u);
            }
            uint32_t f32_one = align64(p_lanes * align_up(tn, kEuBytes / 4u) * 4u);
            uint32_t n_f32 = (cfg.post_act == MatMulPostAct::GeluErf ||
                              cfg.post_act == MatMulPostAct::Silu) ? 6u
                           : (cfg.post_act == MatMulPostAct::GeluTanh ||
                              cfg.post_act == MatMulPostAct::Sigmoid) ? 5u
                           : (cfg.fuse_residual ? 2u : 1u);
            l.post_f32_base = cur;
            l.post_f32_stride = f32_one;
            cur += n_f32 * f32_one;
        }
        l.total_bytes = cur;
        return l;
    };

    std::vector<uint32_t> tm_cands;
    if (decode_path) {
        tm_cands.push_back(plan_rows);
    } else {
        for (uint32_t c : {512u, 256u, 192u, 128u, 64u, 32u, 16u, 1u}) {
            uint32_t v = std::min(plan_rows, c);
            if (v > 0 && std::find(tm_cands.begin(), tm_cands.end(), v) == tm_cands.end()) {
                tm_cands.push_back(v);
            }
        }
    }
    std::vector<uint32_t> tn_cands;
    if (decode_path) {
        uint32_t target_tiles = (max_core_n >= 1024u) ? 8u : 4u;
        uint32_t ideal_tn = align_up(div_up(max_core_n, target_tiles), kNpuNum);
        ideal_tn = std::max<uint32_t>(kNpuNum, std::min<uint32_t>(ideal_tn, 256u));
        for (uint32_t t : {256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            if (t > ideal_tn) continue;
            uint32_t v = std::min(t, max_core_n);
            if ((v % kNpuNum) == 0 && (max_core_n % v) == 0 &&
                std::find(tn_cands.begin(), tn_cands.end(), v) == tn_cands.end()) {
                tn_cands.push_back(v);
            }
        }
        for (uint32_t t : {256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            if (t > ideal_tn) continue;
            uint32_t v = std::min(t, max_core_n);
            if (v > 0 && std::find(tn_cands.begin(), tn_cands.end(), v) == tn_cands.end()) {
                tn_cands.push_back(v);
            }
        }
    }
    for (uint32_t t : {128u, 96u, 64u, 48u, 32u, 16u}) {
        uint32_t v = std::min(t, max_core_n);
        if ((v % kNpuNum) == 0 && (max_core_n % v) == 0 &&
            std::find(tn_cands.begin(), tn_cands.end(), v) == tn_cands.end()) {
            tn_cands.push_back(v);
        }
    }
    for (uint32_t t : {128u, 96u, 64u, 48u, 32u, 16u}) {
        uint32_t v = std::min(t, max_core_n);
        if (v > 0 && std::find(tn_cands.begin(), tn_cands.end(), v) == tn_cands.end()) {
            tn_cands.push_back(v);
        }
    }

    uint32_t chosen_tm = 0, chosen_tk = 0, chosen_tn = 0, chosen_post_tm = 0;
    bool chosen_k_outer = false;
    Bf16Lmem lmem;

    // 1. Try single-K first (prefer largest tm, then largest tn)
    for (uint32_t tm : tm_cands) {
        uint32_t post_tm = (tm <= 64u) ? tm : 64u;
        for (uint32_t tn : tn_cands) {
            Bf16Lmem cand = build_bf16_lmem(tm, cfg.K, tn, post_tm, /*k_outer=*/false);
            if (cand.total_bytes <= kLaneSize) {
                chosen_tm = tm;
                chosen_tk = cfg.K;
                chosen_tn = tn;
                chosen_post_tm = post_tm;
                chosen_k_outer = false;
                lmem = cand;
                break;
            }
        }
        if (chosen_tm > 0) break;
    }

    // 2. If single-K couldn't fit all M rows (e.g. ViT fc2/merger K=4096, M=576+), try K-outer resident-Y!
    if (!decode_path && (chosen_tm == 0 || div_up(plan_rows, chosen_tm) > 1u)) {
        std::vector<uint32_t> k_cands;
        for (uint32_t d : {2u, 3u, 4u, 8u}) {
            if (cfg.K % d == 0 && (cfg.K / d) >= 256u && ((cfg.K / d) % 16u) == 0) {
                k_cands.push_back(cfg.K / d);
            }
        }
        for (uint32_t kc : {2048u, 1024u, 512u, 256u}) {
            if (kc < cfg.K && std::find(k_cands.begin(), k_cands.end(), kc) == k_cands.end()) {
                k_cands.push_back(kc);
            }
        }
        std::sort(k_cands.begin(), k_cands.end(), std::greater<uint32_t>());
        uint32_t std_passes = (chosen_tm > 0) ? div_up(plan_rows, chosen_tm) : UINT32_MAX;

        for (uint32_t tm : tm_cands) {
            if (div_up(plan_rows, tm) >= std_passes) continue;
            uint32_t post_tm = (tm <= 64u) ? tm : 64u;
            for (uint32_t tk : k_cands) {
                for (uint32_t tn : tn_cands) {
                    Bf16Lmem cand = build_bf16_lmem(tm, tk, tn, post_tm, /*k_outer=*/true);
                    if (cand.total_bytes <= kLaneSize) {
                        chosen_tm = tm;
                        chosen_tk = tk;
                        chosen_tn = tn;
                        chosen_post_tm = post_tm;
                        chosen_k_outer = true;
                        lmem = cand;
                        break;
                    }
                }
                if (chosen_k_outer) break;
            }
            if (chosen_k_outer) break;
        }
    }

    if (chosen_tm == 0) {
        throw std::runtime_error("emit_bf16_matmul_4core: failed to find LMEM tiling");
    }

    // Share W over more input rows only if the same K tiles fit. Changing
    // K partitions changes the association of the FP32 partial sums.
    if (rows < cfg.M) {
        for (uint32_t cap : {512u, 256u, 192u, 128u, 64u, 32u, 16u}) {
            const uint32_t tm = std::min(cap, cfg.M);
            if (tm <= chosen_tm || div_up(cfg.M, tm) >= div_up(cfg.M, chosen_tm)) break;
            const uint32_t post_tm = std::min(tm, 64u);
            for (uint32_t tn : tn_cands) {
                const auto cand = build_bf16_lmem(tm, chosen_tk, tn, post_tm, chosen_k_outer);
                if (cand.total_bytes > kLaneSize) continue;
                chosen_tm = tm;
                chosen_tn = tn;
                chosen_post_tm = post_tm;
                lmem = cand;
                break;
            }
        }
    }

    auto load_input = [&](CoreCmdStream& st, uint32_t tm, uint32_t tk, uint32_t row, uint32_t k_off) {
        const uint32_t width = cfg.repeat_input ? cfg.K / 2 : cfg.K;
        if (cfg.repeat_input && tk == cfg.K) {
            auto d = make_s2l_x(tm, tk, width, cfg.tag_input, cfg.offset_input, row, 0, lmem.x_addr);
            d.src_hsize = d.dst_hsize = 2;
            d.src_wsize = d.dst_wsize = static_cast<uint16_t>(width);
            d.src_hstride = 0;
            d.dst_hstride = width;
            st.emit_dma_tensor(d, PatchRole::Input, PatchRole::None, cfg.patch_slot_id);
        } else {
            // K-outer tiles can straddle the two copies. Split the read,
            // never the dot product (changing K changes accumulation order).
            for (uint32_t i = 0; i < tk;) {
                const uint32_t start = (k_off + i) % width;
                const uint32_t span = std::min(tk - i, width - start);
                auto d = make_s2l_x(tm, span, width, cfg.tag_input, cfg.offset_input, row, start, lmem.x_addr + i * 2);
                d.dst_cstride = bf16_eu_stride(tk);
                d.dst_nstride = div_up(tm, kNpuNum) * d.dst_cstride;
                st.emit_dma_tensor(d, PatchRole::Input, PatchRole::None, cfg.patch_slot_id);
                i += span;
            }
        }
        if (cfg.has_in_clamp) {
            auto f32_u = [](float v) { uint32_t u = 0; std::memcpy(&u, &v, sizeof(u)); return u; };
            const uint32_t tk_bf_eu_bytes = bf16_eu_stride(tk) * 2u;
            for (uint32_t r0 = 0; r0 < tm; r0 += kNpuNum) {
                const uint32_t cur_r = std::min(kNpuNum, tm - r0);
                const uint32_t x_strip = lmem.x_addr + (r0 / kNpuNum) * tk_bf_eu_bytes;
                emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_r, tk, lmem.in_clamp_f32, x_strip);
                ArDesc cl;
                cl.tsk_eu_typ = ArEuType::Clamp;
                cl.tsk_opd_num = 3;
                cl.opt_opd1_const = 1;
                cl.opt_opd2_const = 1;
                cl.opt_opd2_sign = 1;
                cl.opt_res0_prec = TiuPrec::Fp32;
                cl.opt_opd0_prec = TiuPrec::Fp32;
                cl.opt_opd1_prec = TiuPrec::Fp32;
                cl.opt_opd2_prec = TiuPrec::Fp32;
                cl.res0_c = static_cast<uint16_t>(cur_r);
                cl.res0_w = static_cast<uint16_t>(tk);
                cl.res0_addr = lmem.in_clamp_f32;
                cl.opd0_addr = lmem.in_clamp_f32;
                cl.opd1_addr = f32_u(cfg.in_clamp_min);
                cl.opd2_addr = f32_u(cfg.in_clamp_max);
                st.emit_ar(cl);
                emit_mm_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_r, tk, x_strip, lmem.in_clamp_f32);
            }
        }
    };

    // Bias and the first residual strip use dedicated storage. Fetch them
    // alongside the producing MM2 and consume them after the DMA fence.
    auto load_post_inputs = [&](CoreCmdStream& st, uint32_t tm, uint32_t tn,
                                uint32_t m_off, uint32_t n_abs) {
        if (cfg.has_bias) {
            uint32_t slot = cfg.bias_slot_id ? cfg.bias_slot_id : cfg.patch_slot_id;
            st.emit_dma_tensor(make_s2l_bias(tn, n_abs, lmem.bias0_addr),
                               PatchRole::Bias, PatchRole::None, slot);
        }
        if (cfg.fuse_residual) {
            st.emit_dma_tensor(make_s2l_x(std::min(chosen_post_tm, tm), tn, cfg.N, cfg.tag_residual,
                                          cfg.offset_residual, m_off, n_abs, lmem.res_bf_addr));
        }
    };

    auto emit_post_ops = [&](CoreCmdStream& st, uint32_t tm, uint32_t tn,
                             uint32_t m_off, uint32_t n_abs,
                             uint32_t y_src_addr, bool src_is_f32, uint32_t y_bf_dst_addr) {
        if (!has_post) {
            if (src_is_f32) {
                emit_mm_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, y_bf_dst_addr, y_src_addr);
            }
            return;
        }
        if (cfg.has_bias) {
            emit_mm_lane_bcast_f32(st, tn, lmem.bias_bc_addr, lmem.bias0_addr);
            if (src_is_f32 && !cfg.has_out_clamp && cfg.post_act == MatMulPostAct::None && !cfg.fuse_residual) {
                // Last use of this accumulator. The whole panel can consume
                // one broadcast and one narrowing, without strip scratch.
                emit_mm_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, tn,
                                   y_src_addr, y_src_addr, lmem.bias_bc_addr);
                emit_mm_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, y_bf_dst_addr, y_src_addr);
                return;
            }
        }

        const uint32_t f0 = lmem.post_f32_base;
        const uint32_t f1 = f0 + lmem.post_f32_stride;
        const uint32_t f2 = f1 + lmem.post_f32_stride;
        const uint32_t f3 = f2 + lmem.post_f32_stride;
        const uint32_t f4 = f3 + lmem.post_f32_stride;
        const uint32_t f5 = f4 + lmem.post_f32_stride;
        const uint32_t tn_bf_eu_bytes = bf16_eu_stride(tn) * 2u;
        const uint32_t tn_f32_eu_bytes = align_up(tn, kEuBytes / 4u) * 4u;

        for (uint32_t r0 = 0; r0 < tm; r0 += chosen_post_tm) {
            const uint32_t cur_r = std::min(chosen_post_tm, tm - r0);
            const uint32_t dst_strip = y_bf_dst_addr + (r0 / kNpuNum) * tn_bf_eu_bytes;
            uint32_t cur_f = f0;

            if (src_is_f32) {
                const uint32_t src_strip = y_src_addr + (r0 / kNpuNum) * tn_f32_eu_bytes;
                if (cfg.has_bias) {
                    emit_mm_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_r, tn, f0, src_strip, lmem.bias_bc_addr);
                } else {
                    cur_f = src_strip;
                }
            } else {
                const uint32_t src_strip = y_src_addr + (r0 / kNpuNum) * tn_bf_eu_bytes;
                emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_r, tn, f0, src_strip);
                if (cfg.has_bias) {
                    emit_mm_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_r, tn, f0, f0, lmem.bias_bc_addr);
                }
            }

            if (cfg.has_out_clamp) {
                auto f32_u = [](float v) { uint32_t u = 0; std::memcpy(&u, &v, sizeof(u)); return u; };
                ArDesc cl;
                cl.tsk_eu_typ = ArEuType::Clamp;
                cl.tsk_opd_num = 3;
                cl.opt_opd1_const = 1;
                cl.opt_opd2_const = 1;
                cl.opt_opd2_sign = 1;
                cl.opt_res0_prec = TiuPrec::Fp32;
                cl.opt_opd0_prec = TiuPrec::Fp32;
                cl.opt_opd1_prec = TiuPrec::Fp32;
                cl.opt_opd2_prec = TiuPrec::Fp32;
                cl.res0_c = static_cast<uint16_t>(cur_r);
                cl.res0_w = static_cast<uint16_t>(tn);
                cl.res0_addr = f0;
                cl.opd0_addr = cur_f;
                cl.opd1_addr = f32_u(cfg.out_clamp_min);
                cl.opd2_addr = f32_u(cfg.out_clamp_max);
                st.emit_ar(cl);
                cur_f = f0;
            }

            if (cfg.post_act == MatMulPostAct::GeluTanh) {
                emit_lmem_fp32_gelu_tanh(st, cur_r, tn, cur_f, f0, f1, f2, f3, f4);
                cur_f = f0;
            } else if (cfg.post_act == MatMulPostAct::GeluErf) {
                emit_lmem_fp32_gelu_erf(st, cur_r, tn, cur_f, f0, f1, f2, f3, f4, f5);
                cur_f = f0;
            } else if (cfg.post_act == MatMulPostAct::Relu) {
                ArDesc mx;
                mx.tsk_eu_typ = ArEuType::Max;
                mx.tsk_opd_num = 2;
                mx.opt_opd1_const = 1;
                mx.opt_res0_prec = TiuPrec::Fp32;
                mx.opt_opd0_prec = TiuPrec::Fp32;
                mx.opt_opd1_prec = TiuPrec::Fp32;
                mx.res0_n = 1;
                mx.res0_c = static_cast<uint16_t>(cur_r);
                mx.res0_h = 1;
                mx.res0_w = static_cast<uint16_t>(tn);
                mx.res0_addr = f0;
                mx.opd0_addr = cur_f;
                mx.opd1_addr = 0u; // IEEE 754 +0.0f
                st.emit_ar(mx);
                cur_f = f0;
            } else if (cfg.post_act == MatMulPostAct::Sigmoid) {
                emit_lmem_fp32_sigmoid(st, cur_r, tn, cur_f, f0, f1, f2, f3, f4);
                cur_f = f0;
            } else if (cfg.post_act == MatMulPostAct::Silu) {
                emit_lmem_fp32_sigmoid(st, cur_r, tn, cur_f, f1, f2, f3, f4, f5);
                emit_mm_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_r, tn, f0, cur_f, f1);
                cur_f = f0;
            }
            if (cfg.fuse_residual) {
                emit_mm_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_r, tn, f1, lmem.res_bf_addr);
                // The current strip has been widened. Refill its BF16 slot
                // in parallel with the FP32 add and conversion to output.
                st.parallel_begin();
                const uint32_t next = r0 + cur_r;
                if (next < tm) {
                    st.emit_dma_tensor(make_s2l_x(std::min(chosen_post_tm, tm - next), tn, cfg.N,
                                                  cfg.tag_residual, cfg.offset_residual, m_off + next,
                                                  n_abs, lmem.res_bf_addr));
                }
                emit_mm_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_r, tn, f0, cur_f, f1);
                cur_f = f0;
            }
            emit_mm_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_r, tn, dst_strip, cur_f);
            if (cfg.fuse_residual) st.parallel_end();
        }
    };

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);
        const uint32_t n_base = core_n_start[c];
        const uint32_t n_len = core_n_len[c];
        const uint32_t m_base = core_m_start[c];
        const uint32_t m_len = core_m_len[c];
        if (n_len == 0 || m_len == 0) continue;
        const uint32_t num_n_tiles = div_up(n_len, chosen_tn);

        auto store_y = [&](uint32_t t, uint32_t tm, uint32_t m_off) {
            const uint32_t local_n = t * chosen_tn;
            const uint32_t tn = std::min(chosen_tn, n_len - local_n);
            // K-outer MM2 writes an FP32 slot. The single BF16 slot stays
            // untouched until the next post-op, after parallel_end().
            const uint32_t buf = chosen_k_outer ? 0u : (t & 1u);
            st.emit_dma_tensor(make_l2s_y(tm, tn, cfg.N, lmem.y_out_addr[buf], cfg.tag_output,
                                          cfg.offset_output, m_off, n_base + local_n),
                               PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
        };

        if (!chosen_k_outer) {
            for (uint32_t lm = 0; lm < m_len; lm += chosen_tm) {
                const uint32_t m_off = m_base + lm;
                const uint32_t tm = std::min(chosen_tm, m_len - lm);
                load_input(st, tm, cfg.K, m_off, 0);

                auto load_w = [&](uint32_t t_idx) {
                    uint32_t local_n = t_idx * chosen_tn;
                    uint32_t tn = std::min(chosen_tn, n_len - local_n);
                    st.emit_dma_tensor(
                        make_s2l_bf16_w(tn, cfg.K, cfg.K, n_base + local_n, 0, lmem.w_addr[t_idx & 1u]),
                        PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                };
                load_w(0);
                for (uint32_t t = 0; t < num_n_tiles; ++t) {
                    const uint32_t local_n = t * chosen_tn;
                    const uint32_t tn = std::min(chosen_tn, n_len - local_n);
                    const uint32_t buf = t & 1u;

                    st.parallel_begin();
                    if (t + 1 < num_n_tiles) load_w(t + 1);
                    if (t > 0) store_y(t - 1, tm, m_off);
                    load_post_inputs(st, tm, tn, m_off, n_base + local_n);

                    if (decode_path) {
                        st.emit_mm2(make_mm2_nt(tn, cfg.K, tm, lmem.w_addr[buf], lmem.x_addr,
                                                lmem.yt_addr, false));
                        st.emit_cw_bc(make_wc_ts_2d(tm, tn, lmem.yt_addr, lmem.y_out_addr[buf]));
                    } else if (has_post) {
                        st.emit_mm2(make_mm2_nt(tm, cfg.K, tn, lmem.x_addr, lmem.w_addr[buf],
                                                lmem.y_f32_addr, false, TiuPrec::Fp32));
                    } else {
                        st.emit_mm2(make_mm2_nt(tm, cfg.K, tn, lmem.x_addr, lmem.w_addr[buf],
                                                lmem.y_out_addr[buf], false));
                    }
                    st.parallel_end();

                    if (has_post) {
                        if (decode_path) {
                            emit_post_ops(st, tm, tn, m_off, n_base + local_n,
                                          lmem.y_out_addr[buf], /*src_is_f32=*/false, lmem.y_out_addr[buf]);
                        } else {
                            emit_post_ops(st, tm, tn, m_off, n_base + local_n,
                                          lmem.y_f32_addr, /*src_is_f32=*/true, lmem.y_out_addr[buf]);
                        }
                    }
                }
                store_y(num_n_tiles - 1, tm, m_off);
            }
        } else {
            // K-outer resident-Y BF16 Dense MatMul
            const uint32_t num_k_tiles = div_up(cfg.K, chosen_tk);
            for (uint32_t lm = 0; lm < m_len; lm += chosen_tm) {
                const uint32_t m_off = m_base + lm;
                const uint32_t tm = std::min(chosen_tm, m_len - lm);

                for (uint32_t k_idx = 0; k_idx < num_k_tiles; ++k_idx) {
                    const uint32_t k_off = k_idx * chosen_tk;
                    const uint32_t tk = std::min(chosen_tk, cfg.K - k_off);
                    const bool accum = (k_idx > 0);
                    const bool is_last_k = (k_idx + 1 == num_k_tiles);

                    load_input(st, tm, tk, m_off, k_off);

                    auto load_w = [&](uint32_t t_idx) {
                        uint32_t local_n = t_idx * chosen_tn;
                        uint32_t tn = std::min(chosen_tn, n_len - local_n);
                        st.emit_dma_tensor(
                            make_s2l_bf16_w(tn, tk, cfg.K, n_base + local_n, k_off, lmem.w_addr[t_idx & 1u]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                    };

                    load_w(0);
                    for (uint32_t t = 0; t < num_n_tiles; ++t) {
                        const uint32_t local_n = t * chosen_tn;
                        const uint32_t tn = std::min(chosen_tn, n_len - local_n);
                        const uint32_t buf = t & 1u;
                        const uint32_t y_slot = lmem.y_all_base + t * lmem.y_all_stride;

                        st.parallel_begin();
                        if (t + 1 < num_n_tiles) load_w(t + 1);
                        if (is_last_k) {
                            if (t > 0) store_y(t - 1, tm, m_off);
                            load_post_inputs(st, tm, tn, m_off, n_base + local_n);
                        }
                        if (!accum) {
                            st.emit_mm2(make_mm2_nt(tm, tk, tn, lmem.x_addr, lmem.w_addr[buf],
                                                    y_slot, false, TiuPrec::Fp32));
                        } else {
                            st.emit_mm2(make_mm2_nt(tm, tk, tn, lmem.x_addr, lmem.w_addr[buf],
                                                    lmem.y_part_addr, false, TiuPrec::Fp32));
                            emit_mm_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tn,
                                           y_slot, y_slot, lmem.y_part_addr);
                        }
                        st.parallel_end();

                        if (is_last_k) {
                            emit_post_ops(st, tm, tn, m_off, n_base + local_n,
                                          y_slot, /*src_is_f32=*/true, lmem.y_out_addr[0]);
                            if (t + 1 == num_n_tiles) store_y(t, tm, m_off);
                        }
                    }
                }
            }
        }
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.end_msg_id);
    }
    return lmem.total_bytes;
}

void emit_dequant_weight_tile_lmem(CoreCmdStream& st, uint32_t tn, uint32_t tk,
                                   uint32_t group_size, uint32_t weight_bits, bool weight_signed,
                                   uint32_t w_lo_lmem, uint32_t w_hi_lmem,
                                   uint32_t u8_q_lmem, uint32_t q_lmem, uint32_t dq_lmem,
                                   uint16_t sym_zp_bf16, bool scale_preexpanded,
                                   uint32_t full_k) {
    const uint32_t layout_k = (full_k > 0u) ? full_k : tk;
    emit_dequant_weight_tile(st, tn, tk, group_size, weight_bits, weight_signed,
                             w_lo_lmem, w_hi_lmem, u8_q_lmem, q_lmem, dq_lmem,
                             sym_zp_bf16, scale_preexpanded,
                             w5_layout_for_k(layout_k));
}

} // namespace cv84x6
