#include "cv84x6/jit_loop.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

namespace cv84x6 {

namespace {

template <typename Fn>
inline void run_for_cores(uint32_t num_cores, bool parallel, Fn&& fn) {
    if (!parallel || num_cores <= 1u) {
        for (uint32_t c = 0; c < num_cores; ++c) fn(c);
        return;
    }
    std::array<std::thread, kCoreNum> workers;
    for (uint32_t c = 1; c < num_cores; ++c) {
        workers[c] = std::thread([&fn, c]() { fn(c); });
    }
    fn(0);
    for (uint32_t c = 1; c < num_cores; ++c) {
        workers[c].join();
    }
}

inline uint32_t align64(uint32_t v) { return align_up(v, 64u); }

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline uint32_t eu_elems(DmaFormat fmt) {
    switch (fmt) {
        case DmaFormat::Int8:  return 32;
        case DmaFormat::Bf16:
        case DmaFormat::Fp16:
        case DmaFormat::Int16: return 16;
        case DmaFormat::Fp32:
        case DmaFormat::Int32: return 8;
        default:               return 16;
    }
}

inline uint32_t prec_eu_elems(TiuPrec p) {
    switch (p) {
        case TiuPrec::Int8:  return 32;
        case TiuPrec::Bf16:
        case TiuPrec::Int16: return 16;
        case TiuPrec::Fp32:
        case TiuPrec::Int32: return 8;
        default:             return 16;
    }
}

inline uint32_t prec_elem_bytes(TiuPrec p) {
    switch (p) {
        case TiuPrec::Int8:  return 1;
        case TiuPrec::Bf16:
        case TiuPrec::Int16: return 2;
        case TiuPrec::Fp32:
        case TiuPrec::Int32: return 4;
        default:             return 2;
    }
}

inline uint32_t lmem_tensor_bytes(uint32_t c, uint32_t w, TiuPrec p, uint32_t n = 1u) {
    const uint32_t slices = (c + kNpuNum - 1u) / kNpuNum;
    const uint32_t row_bytes = align_up(w * prec_elem_bytes(p), kEuBytes);
    return n * slices * row_bytes;
}

inline uint32_t u8_eu_stride(uint32_t bytes) {
    return align_up(bytes, kEuBytes);
}

inline uint32_t plane0_k_bytes(uint32_t K, uint32_t weight_bits) {
    if (weight_bits == 8) return K;
    if (weight_bits == 4 || weight_bits == 5 || weight_bits == 6) return K / 2u;
    throw std::invalid_argument("Unsupported weight_bits: " + std::to_string(weight_bits));
}

inline uint32_t plane1_k_bytes(uint32_t K, uint32_t weight_bits) {
    if (weight_bits == 5) return K / 8u;
    if (weight_bits == 6) return K / 4u;
    return 0u;
}

inline void partition_rows_cores(uint32_t M, uint32_t num_cores,
                                 uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    const uint32_t base = M / num_cores;
    const uint32_t rem = M % num_cores;
    uint32_t off = 0;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        if (c < num_cores) {
            out_start[c] = off;
            out_len[c] = base + (c < rem ? 1u : 0u);
            off += out_len[c];
        } else {
            out_start[c] = 0;
            out_len[c] = 0;
        }
    }
}

inline void partition_n_cores(uint32_t N, uint32_t num_cores,
                              uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    const uint32_t blocks = N / kNpuNum;
    const uint32_t base = blocks / num_cores;
    const uint32_t rem = blocks % num_cores;
    uint32_t off = 0;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        if (c < num_cores) {
            out_start[c] = off;
            out_len[c] = (base + (c < rem ? 1u : 0u)) * kNpuNum;
            off += out_len[c];
        } else {
            out_start[c] = 0;
            out_len[c] = 0;
        }
    }
}

inline DmaTensorDesc make_s2l_2d(uint32_t rows, uint32_t cols, uint32_t ddr_row_stride,
                                 DmaFormat fmt, uint8_t tag, uint64_t g_byte_off, uint32_t l_off) {
    const uint32_t w_eu = align_up(cols, eu_elems(fmt));
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(rows);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(cols);
    d.src_nstride = rows * ddr_row_stride;
    d.src_cstride = ddr_row_stride;
    d.src_hstride = ddr_row_stride;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(rows);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(cols);
    d.dst_nstride = div_up(rows, kNpuNum) * w_eu;
    d.dst_cstride = w_eu;
    d.dst_hstride = w_eu;
    d.dst_wstride = 1;

    d.src_addr = make_tagged_addr(tag, g_byte_off);
    d.dst_addr = make_lmem_dma_addr(l_off);
    return d;
}

inline DmaTensorDesc make_l2s_2d(uint32_t rows, uint32_t cols, uint32_t ddr_row_stride,
                                 DmaFormat fmt, uint32_t l_off, uint8_t tag, uint64_t g_byte_off) {
    const uint32_t w_eu = align_up(cols, eu_elems(fmt));
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(rows);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(cols);
    d.src_nstride = div_up(rows, kNpuNum) * w_eu;
    d.src_cstride = w_eu;
    d.src_hstride = w_eu;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(rows);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(cols);
    d.dst_nstride = rows * ddr_row_stride;
    d.dst_cstride = ddr_row_stride;
    d.dst_hstride = ddr_row_stride;
    d.dst_wstride = 1;

    d.src_addr = make_lmem_dma_addr(l_off);
    d.dst_addr = make_tagged_addr(tag, g_byte_off);
    return d;
}

inline DmaTensorDesc make_s2l_3d_16lane_strided(uint32_t n_rows, uint32_t w_lane,
                                                uint32_t ddr_row_stride, DmaFormat fmt,
                                                uint8_t tag, uint64_t g_byte_off, uint32_t l_off) {
    const uint32_t w_eu = align_up(w_lane, eu_elems(fmt));
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = static_cast<uint16_t>(n_rows);
    d.src_csize = static_cast<uint16_t>(kNpuNum);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w_lane);
    d.src_nstride = ddr_row_stride;
    d.src_cstride = w_lane;
    d.src_hstride = w_lane;
    d.src_wstride = 1;

    d.dst_nsize = static_cast<uint16_t>(n_rows);
    d.dst_csize = static_cast<uint16_t>(kNpuNum);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w_lane);
    d.dst_nstride = w_eu;
    d.dst_cstride = w_eu;
    d.dst_hstride = w_eu;
    d.dst_wstride = 1;

    d.src_addr = make_tagged_addr(tag, g_byte_off);
    d.dst_addr = make_lmem_dma_addr(l_off);
    return d;
}

inline DmaTensorDesc make_l2s_3d_16lane_strided(uint32_t n_rows, uint32_t w_lane,
                                                uint32_t ddr_row_stride, DmaFormat fmt,
                                                uint32_t l_off, uint8_t tag, uint64_t g_byte_off) {
    const uint32_t w_eu = align_up(w_lane, eu_elems(fmt));
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = static_cast<uint16_t>(n_rows);
    d.src_csize = static_cast<uint16_t>(kNpuNum);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w_lane);
    d.src_nstride = w_eu;
    d.src_cstride = w_eu;
    d.src_hstride = w_eu;
    d.src_wstride = 1;

    d.dst_nsize = static_cast<uint16_t>(n_rows);
    d.dst_csize = static_cast<uint16_t>(kNpuNum);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w_lane);
    d.dst_nstride = ddr_row_stride;
    d.dst_cstride = w_lane;
    d.dst_hstride = w_lane;
    d.dst_wstride = 1;

    d.src_addr = make_lmem_dma_addr(l_off);
    d.dst_addr = make_tagged_addr(tag, g_byte_off);
    return d;
}

inline DmaTensorDesc make_s2l_scale_zp(uint32_t tn, uint32_t ng_tile, uint32_t ng_total,
                                       uint8_t tag_q, uint64_t off_q,
                                       uint32_t n_off, uint32_t grp_off, uint32_t dst_lmem,
                                       uint16_t sym_zp_bf16 = 0) {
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

    const uint64_t eb = sym2b ? 2ULL : 4ULL;
    d.src_addr = make_tagged_addr(tag_q, off_q + (static_cast<uint64_t>(n_off) * ng_total + grp_off) * eb);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

inline DmaTensorDesc make_s2l_weight_plane(uint32_t tn, uint32_t tk_bytes, uint32_t k_total_bytes,
                                           uint8_t tag_w, uint64_t off_w,
                                           uint32_t n_off, uint32_t k_byte_off, uint32_t dst_lmem) {
    const uint32_t w_eu = u8_eu_stride(tk_bytes);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Int8;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tn);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(tk_bytes);
    d.src_nstride = tn * k_total_bytes;
    d.src_cstride = k_total_bytes;
    d.src_hstride = k_total_bytes;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tn);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(tk_bytes);
    d.dst_nstride = div_up(tn, kNpuNum) * w_eu;
    d.dst_cstride = w_eu;
    d.dst_hstride = w_eu;
    d.dst_wstride = 1;

    d.src_addr = make_tagged_addr(tag_w, off_w + static_cast<uint64_t>(n_off) * k_total_bytes + k_byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

inline DmaTensorDesc make_s2l_weight_lane_major(uint32_t tn, uint32_t slice_n, uint32_t row_bytes,
                                                uint8_t tag_w, uint64_t off_w, uint32_t dst_lmem) {
    assert((tn % kNpuNum) == 0 && (slice_n % kNpuNum) == 0 && (row_bytes % kEuBytes) == 0);
    const uint32_t row_u32 = row_bytes / 4u;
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

    d.src_addr = make_tagged_addr(tag_w, off_w);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

inline DmaTensorDesc make_s2l_scale_lane_major(uint32_t tn, uint32_t slice_n, uint32_t ng_total,
                                               uint8_t tag_q, uint64_t off_q, uint32_t dst_lmem,
                                               uint16_t sym_zp_bf16 = 0) {
    assert((tn % kNpuNum) == 0 && (slice_n % kNpuNum) == 0);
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

    d.src_addr = make_tagged_addr(tag_q, off_q);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

inline DmaGatherDesc make_s2l_gather_weight(uint32_t tn, uint32_t row_bytes,
                                            uint64_t expert_stride, uint32_t n_experts,
                                            uint8_t tag_w, uint64_t slice_base_off,
                                            uint32_t ln_in_slice,
                                            uint32_t idx_lmem_addr, uint32_t dst_lmem,
                                            uint32_t lane_major_slice_n = 0) {
    assert((row_bytes % 4u) == 0 && (expert_stride % 4u) == 0);
    const uint32_t row_u32 = row_bytes / 4u;
    const uint32_t src_hstr_u32 = static_cast<uint32_t>(expert_stride / 4u);
    DmaGatherDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Int32;
    if (lane_major_slice_n > 0) {
        assert((tn % kNpuNum) == 0 && (lane_major_slice_n % kNpuNum) == 0 &&
               (ln_in_slice % kNpuNum) == 0 && (row_bytes % kEuBytes) == 0);
        const uint32_t w_u32 = (tn / kNpuNum) * row_u32;
        const uint32_t src_cstr_u32 = (lane_major_slice_n / kNpuNum) * row_u32;
        d.src_csize = kNpuNum;
        d.src_hsize = n_experts;
        d.src_wsize = static_cast<uint16_t>(w_u32);
        d.src_cstride = src_cstr_u32;
        d.src_hstride = static_cast<uint16_t>(src_hstr_u32);
        d.dst_csize = kNpuNum;
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(w_u32);
        d.dst_cstride = w_u32;
        d.dst_hstride = static_cast<uint16_t>(w_u32);
        d.src_addr = make_tagged_addr(tag_w, slice_base_off + static_cast<uint64_t>(ln_in_slice / kNpuNum) * row_bytes);
    } else {
        d.src_csize = tn;
        d.src_hsize = n_experts;
        d.src_wsize = static_cast<uint16_t>(row_u32);
        d.src_cstride = row_u32;
        d.src_hstride = static_cast<uint16_t>(src_hstr_u32);
        const uint32_t dst_cstr_u32 = u8_eu_stride(row_bytes) / 4u;
        d.dst_csize = tn;
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(row_u32);
        d.dst_cstride = dst_cstr_u32;
        d.dst_hstride = static_cast<uint16_t>(dst_cstr_u32);
        d.src_addr = make_tagged_addr(tag_w, slice_base_off + static_cast<uint64_t>(ln_in_slice) * row_bytes);
    }
    d.index_csize = 1;
    d.index_hsize = 1;
    d.index_cstride = 1;
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    d.index_addr = make_lmem_dma_addr(idx_lmem_addr);
    return d;
}

inline DmaGatherDesc make_s2l_gather_scale(uint32_t tn, uint32_t ng,
                                           uint64_t expert_stride, uint32_t n_experts,
                                           uint16_t sym_zp_bf16,
                                           uint8_t tag_q, uint64_t slice_base_off,
                                           uint32_t ln_in_slice,
                                           uint32_t idx_lmem_addr, uint32_t dst_lmem,
                                           uint32_t lane_major_slice_n = 0) {
    const bool sym2b = (sym_zp_bf16 != 0);
    const uint64_t elem_b = sym2b ? 2ULL : 4ULL;
    const uint32_t src_hstr = static_cast<uint32_t>(expert_stride / elem_b);
    DmaGatherDesc d;
    d.stride_enable = 1;
    d.src_data_format = sym2b ? DmaFormat::Int16 : DmaFormat::Int32;
    if (lane_major_slice_n > 0) {
        const uint32_t w_elems = (tn / kNpuNum) * ng;
        const uint32_t src_cstr = (lane_major_slice_n / kNpuNum) * ng;
        d.src_csize = kNpuNum;
        d.src_hsize = n_experts;
        d.src_wsize = static_cast<uint16_t>(w_elems);
        d.src_cstride = src_cstr;
        d.src_hstride = static_cast<uint16_t>(src_hstr);
        d.dst_csize = kNpuNum;
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(w_elems);
        d.dst_cstride = w_elems;
        d.dst_hstride = static_cast<uint16_t>(w_elems);
        d.src_addr = make_tagged_addr(tag_q, slice_base_off + static_cast<uint64_t>(ln_in_slice / kNpuNum) * ng * elem_b);
    } else {
        d.src_csize = tn;
        d.src_hsize = n_experts;
        d.src_wsize = static_cast<uint16_t>(ng);
        d.src_cstride = ng;
        d.src_hstride = static_cast<uint16_t>(src_hstr);
        d.dst_csize = tn;
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(ng);
        d.dst_cstride = ng;
        d.dst_hstride = static_cast<uint16_t>(ng);
        d.src_addr = make_tagged_addr(tag_q, slice_base_off + static_cast<uint64_t>(ln_in_slice) * ng * elem_b);
    }
    d.index_csize = 1;
    d.index_hsize = 1;
    d.index_cstride = 1;
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    d.index_addr = make_lmem_dma_addr(idx_lmem_addr);
    return d;
}

inline void emit_ar_bin(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                        uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1,
                        uint32_t n = 1u) {
    ArDesc d;
    d.tsk_eu_typ = op;
    d.tsk_opd_num = 2;
    d.opt_res0_prec = prec;
    d.opt_opd0_prec = prec;
    d.opt_opd1_prec = prec;
    d.res0_n = static_cast<uint16_t>(n);
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = s0;
    d.opd1_addr = s1;
    st.emit_ar(d);
}

inline void emit_ar_const(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                          uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t imm,
                          uint32_t n = 1u) {
    ArDesc d;
    d.tsk_eu_typ = op;
    d.tsk_opd_num = 2;
    d.opt_opd1_const = 1;
    d.opt_res0_prec = prec;
    d.opt_opd0_prec = prec;
    d.opt_opd1_prec = prec;
    d.res0_n = static_cast<uint16_t>(n);
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = s0;
    d.opd1_addr = imm;
    st.emit_ar(d);
}

inline void emit_ar_cast(CoreCmdStream& st, TiuPrec dst_prec, TiuPrec src_prec,
                         uint32_t c, uint32_t w, uint32_t dst, uint32_t src, uint32_t n = 1u) {
    ArDesc d;
    d.tsk_eu_typ = ArEuType::Cast;
    d.tsk_opd_num = 1;
    d.opt_res0_prec = dst_prec;
    d.opt_opd0_prec = src_prec;
    d.res0_n = static_cast<uint16_t>(n);
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = src;
    st.emit_ar(d);
}

inline void emit_ar_copy(CoreCmdStream& st, TiuPrec prec,
                         uint32_t c, uint32_t w, uint32_t dst, uint32_t src, uint32_t n = 1u) {
    ArDesc d;
    d.tsk_eu_typ = ArEuType::Copy;
    d.tsk_opd_num = 1;
    d.opt_res0_prec = prec;
    d.opt_opd0_prec = prec;
    d.res0_n = static_cast<uint16_t>(n);
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = src;
    st.emit_ar(d);
}

inline void emit_ar_zero_f32(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t dst, uint32_t n = 1u) {
    ArDesc d;
    d.tsk_eu_typ = ArEuType::Copy;
    d.tsk_opd_num = 1;
    d.opt_opd0_const = 1;
    d.opt_res0_prec = TiuPrec::Fp32;
    d.opt_opd0_prec = TiuPrec::Fp32;
    d.res0_n = static_cast<uint16_t>(n);
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = 0;
    st.emit_ar(d);
}

inline void emit_ar_bcast_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                            uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1_col) {
    const uint32_t eu = prec_eu_elems(prec);
    ArDesc d;
    d.tsk_eu_typ = op;
    d.tsk_opd_num = 2;
    d.opt_res0_prec = prec;
    d.opt_opd0_prec = prec;
    d.opt_opd1_prec = prec;
    d.short_res0_str = ShortStride::AlignEu;
    d.short_opd0_str = ShortStride::AlignEu;
    d.short_opd1_str = ShortStride::UserStride;
    d.opd1_n_str = div_up(c, kNpuNum) * eu;
    d.opd1_c_str = eu;
    d.opd1_h_str = 0;
    d.opd1_w_str = 0;
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = s0;
    d.opd1_addr = s1_col;
    st.emit_ar(d);
}

inline void emit_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                            uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1_bc) {
    const uint32_t w_eu = align_up(w, prec_eu_elems(prec));
    ArDesc d;
    d.tsk_eu_typ = op;
    d.tsk_opd_num = 2;
    d.opt_res0_prec = prec;
    d.opt_opd0_prec = prec;
    d.opt_opd1_prec = prec;
    d.short_res0_str = ShortStride::AlignEu;
    d.short_opd0_str = ShortStride::AlignEu;
    d.short_opd1_str = ShortStride::UserStride;
    d.opd1_n_str = 0;
    d.opd1_c_str = 0;
    d.opd1_h_str = w_eu;
    d.opd1_w_str = 1;
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = s0;
    d.opd1_addr = s1_bc;
    st.emit_ar(d);
}

// Broadcast a [16, 1] scalar (replicated across all 16 lanes) across BOTH c and w
inline void emit_ar_bcast_cw(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                             uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1_bc) {
    ArDesc d;
    d.tsk_eu_typ = op;
    d.tsk_opd_num = 2;
    d.opt_res0_prec = prec;
    d.opt_opd0_prec = prec;
    d.opt_opd1_prec = prec;
    d.short_res0_str = ShortStride::AlignEu;
    d.short_opd0_str = ShortStride::AlignEu;
    d.short_opd1_str = ShortStride::UserStride;
    d.opd1_n_str = 0;
    d.opd1_c_str = 0;
    d.opd1_h_str = 0;
    d.opd1_w_str = 0;
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = s0;
    d.opd1_addr = s1_bc;
    st.emit_ar(d);
}

// Broadcast a single lane-0 vector [1, 1, 1, w] across all 16 lanes [1, 16, 1, w]
inline void emit_lane_bcast(CoreCmdStream& st, TiuPrec prec, uint32_t w, uint32_t dst_bc, uint32_t src_l0) {
    CwBcDesc bc;
    bc.tsk_eu_typ = CwBcEuType::LBc;
    bc.opt_res0_prec = prec;
    bc.res0_n = 1;
    bc.res0_c = kNpuNum;
    bc.res0_h = 1;
    bc.res0_w = static_cast<uint16_t>(w);
    bc.opd0_c = 1;
    bc.opd0_w = static_cast<uint16_t>(w);
    bc.res0_addr = dst_bc;
    bc.opd0_addr = src_l0;
    st.emit_cw_bc(bc);
}

inline void emit_reduce_w(CoreCmdStream& st, ReduceEuType op, TiuPrec prec,
                          uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ReduceDesc r;
    r.tsk_eu_typ = op;
    r.opt_res0_prec = prec;
    r.opt_opd0_prec = prec;
    r.res0_n = 1;
    r.res0_c = static_cast<uint16_t>(c);
    r.res0_h = 1;
    r.res0_w = 1;
    r.opd0_n = 1;
    r.opd0_c = static_cast<uint16_t>(c);
    r.opd0_h = 1;
    r.opd0_w = static_cast<uint16_t>(w);
    r.res0_addr = dst;
    r.opd0_addr = src;
    st.emit_reduce(r);
}

inline void emit_rsqrt_pos_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                                uint32_t dst, uint32_t src) {
    SfuDesc d;
    d.tsk_eu_typ = SfuEuType::Rsqrt;
    d.opt_res0_prec = TiuPrec::Fp32;
    d.opt_opd0_prec = TiuPrec::Fp32;
    d.opd2_n_str = 2; // 3 Newton-Raphson iterations (~6 digits exact)
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = src;
    st.emit_sfu(d);
}

inline void emit_rcp_pos_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                              uint32_t dst, uint32_t src) {
    emit_rsqrt_pos_fp32(st, c, w, dst, src);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, dst, dst, dst);
}

inline Mm2Desc make_mm2(Mm2EuType typ, uint32_t left_rows, uint32_t right_cols,
                        uint32_t right_rows, uint32_t inner_k,
                        uint32_t left_lmem, uint32_t right_lmem, uint32_t out_lmem,
                        TiuPrec res_prec, bool accum = false) {
    Mm2Desc d;
    d.tsk_eu_typ = typ;
    d.opt_res0_prec = res_prec;
    d.opt_opd0_prec = TiuPrec::Bf16;
    d.opt_opd1_prec = TiuPrec::Bf16;
    d.opt_res_add = accum ? 1 : 0;
    d.res0_addr = out_lmem;
    d.opd0_addr = left_lmem;
    d.opd1_addr = right_lmem;
    if (typ == Mm2EuType::NT) {
        d.res0_c = static_cast<uint16_t>(left_rows);
        d.res0_w = static_cast<uint16_t>(right_cols);
        d.opd1_c = static_cast<uint16_t>(right_rows);
        d.opd1_w = static_cast<uint16_t>(inner_k);
    } else {
        d.res0_c = static_cast<uint16_t>(left_rows);
        d.res0_w = static_cast<uint16_t>(right_cols);
        d.opd1_c = static_cast<uint16_t>(inner_k);
        d.opd1_w = static_cast<uint16_t>(right_cols);
    }
    return d;
}

// Compute SiTU in LMEM FP32:
//   act = situ_beta * tanh(gate / situ_beta) * sigmoid(gate)
//   lin = (situ_linear_beta > 0) ? situ_linear_beta * tanh(up / situ_linear_beta) : up
//   out = act * lin
inline void emit_lmem_fp32_situ(CoreCmdStream& st, uint32_t c, uint32_t w,
                                uint32_t gate_f, uint32_t up_f, uint32_t out_f,
                                float situ_beta, float situ_linear_beta,
                                uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    // t0 = situ_beta * tanh(gate / situ_beta)
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, t0, gate_f, f32_bits(1.0f / situ_beta));
    emit_lmem_fp32_tanh(st, c, w, t0, t0, t1, t2, t3, t4);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, t0, t0, f32_bits(situ_beta));

    // t1 = sigmoid(gate); out_f = t0 * t1
    emit_lmem_fp32_sigmoid(st, c, w, gate_f, t1, t2, t3, t4, out_f);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_f, t0, t1);

    if (situ_linear_beta > 0.0f) {
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, t0, up_f, f32_bits(1.0f / situ_linear_beta));
        emit_lmem_fp32_tanh(st, c, w, t0, t0, t1, t2, t3, t4);
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, t0, t0, f32_bits(situ_linear_beta));
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_f, out_f, t0);
    } else {
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_f, out_f, up_f);
    }
}

} // namespace

// ============================================================================
// 1. Per-Head L2-Norm Clip / Unweighted Per-Head RMSNorm (+ optional scale & tau)
// ============================================================================

uint32_t emit_l2_clip_4core(MultiCoreCmdBuffer& cmd_buf, const L2ClipConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t M = cfg.M;
    const uint32_t H = cfg.n_heads;
    const uint32_t D = cfg.head_dim;
    if (M == 0 || H == 0 || D == 0 || (D % 16u) != 0 ||
        (!cfg.is_rms_norm && cfg.threshold <= 0.0f)) {
        throw std::invalid_argument("L2ClipConfig: invalid dimensions or threshold");
    }

    const uint32_t total_rows = M * H;
    uint32_t r_start[kCoreNum] = {0}, r_len[kCoreNum] = {0};
    partition_rows_cores(total_rows, num_cores, r_start, r_len);

    // Tile up to 16 (m, h) rows in parallel across 16 NPU lanes.
    // Preload scale [H, D] once per core when M > 1 and LMEM allows, eliminating M-fold scale DMAs.
    uint32_t max_tr = std::min<uint32_t>(kNpuNum, std::max<uint32_t>(1u, total_rows));
    const uint32_t scale_all_sz = (cfg.has_scale && M > 1u) ? align64(lmem_tensor_bytes(H, D, TiuPrec::Fp32)) : 0u;
    auto calc_lmem = [&](uint32_t tr, bool preload_sc, bool db) {
        uint32_t sz = 0;
        sz += (db ? 2u : 1u) * align64(lmem_tensor_bytes(tr, D, TiuPrec::Bf16)); // bf_buf[2]
        sz += align64(lmem_tensor_bytes(tr, D, TiuPrec::Fp32));                  // x_f
        sz += align64(lmem_tensor_bytes(tr, D, TiuPrec::Fp32));                  // tmp_f (sq or scale)
        sz += align64(lmem_tensor_bytes(tr, 1u, TiuPrec::Fp32));                 // red_f
        sz += align64(lmem_tensor_bytes(tr, 1u, TiuPrec::Fp32));                 // tau_f
        if (preload_sc) sz += scale_all_sz;
        return sz;
    };
    while (max_tr > 1u && calc_lmem(max_tr, false, false) > kLaneSize) {
        max_tr = std::max<uint32_t>(1u, max_tr / 2u);
    }
    const bool preload_scale = (scale_all_sz > 0u) && (calc_lmem(max_tr, true, false) <= kLaneSize);
    const bool use_db = (calc_lmem(max_tr, preload_scale, true) <= kLaneSize);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_addr[2] = {
        alloc(lmem_tensor_bytes(max_tr, D, TiuPrec::Bf16)),
        use_db ? alloc(lmem_tensor_bytes(max_tr, D, TiuPrec::Bf16)) : 0u,
    };
    const uint32_t bf_slot1 = use_db ? bf_addr[1] : bf_addr[0];
    const uint32_t x_addr = alloc(lmem_tensor_bytes(max_tr, D, TiuPrec::Fp32));
    const uint32_t tmp_addr = alloc(lmem_tensor_bytes(max_tr, D, TiuPrec::Fp32));
    const uint32_t red_addr = alloc(lmem_tensor_bytes(max_tr, 1u, TiuPrec::Fp32));
    const uint32_t tau_addr = alloc(lmem_tensor_bytes(max_tr, 1u, TiuPrec::Fp32));
    const uint32_t scale_all_addr = preload_scale ? alloc(scale_all_sz) : 0u;
    const uint32_t scale_slice_b = lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32);
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("L2Clip LMEM overflow");
    }

    const float thresh_sq = cfg.threshold * cfg.threshold;
    const float inv_d = 1.0f / static_cast<float>(D);

    struct TileJob {
        uint32_t r_cur, m, h0, tr;
        bool use_preloaded_sc;
    };
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (r_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        if (preload_scale) {
            st.emit_dma_tensor(make_s2l_2d(H, D, D, DmaFormat::Fp32,
                                           cfg.tag_aux, cfg.offset_scale, scale_all_addr));
        }

        std::vector<TileJob> jobs;
        jobs.reserve(div_up(r_len[c], std::max<uint32_t>(1u, max_tr)) + 4u);
        uint32_t r_cur = r_start[c];
        const uint32_t r_end = r_start[c] + r_len[c];
        while (r_cur < r_end) {
            const uint32_t m = r_cur / H;
            const uint32_t h0 = r_cur % H;
            uint32_t tr = std::min({max_tr, r_end - r_cur, H - h0});
            const bool aligned_h0 = ((h0 % kNpuNum) == 0u);
            if (preload_scale && !aligned_h0) {
                // Keep any unaligned partial start bounded to the next 16-head boundary
                tr = std::min(tr, kNpuNum - (h0 % kNpuNum));
            }
            jobs.push_back({r_cur, m, h0, tr, preload_scale && aligned_h0});
            r_cur += tr;
        }

        auto load_x = [&](const TileJob& jb, uint32_t slot) {
            const uint64_t row_off = static_cast<uint64_t>(jb.r_cur) * D * 2ULL;
            st.emit_dma_tensor(make_s2l_2d(jb.tr, D, D, DmaFormat::Bf16,
                                           cfg.tag_act, cfg.offset_in + row_off, slot ? bf_slot1 : bf_addr[0]));
        };
        auto store_x = [&](const TileJob& jb, uint32_t slot) {
            const uint64_t row_off = static_cast<uint64_t>(jb.r_cur) * D * 2ULL;
            st.emit_dma_tensor(make_l2s_2d(jb.tr, D, D, DmaFormat::Bf16,
                                           slot ? bf_slot1 : bf_addr[0], cfg.tag_act, cfg.offset_out + row_off));
        };

        if (use_db && !jobs.empty()) {
            load_x(jobs[0], 0u);
            uint32_t last_tau_m = UINT32_MAX;
            for (size_t ji = 0; ji < jobs.size(); ++ji) {
                const auto& jb = jobs[ji];
                const uint32_t cur_s = static_cast<uint32_t>(ji & 1u);
                const uint32_t nxt_s = cur_s ^ 1u;
                const uint32_t cur_bf = cur_s ? bf_slot1 : bf_addr[0];

                const bool need_tau = cfg.has_tau && (jb.m != last_tau_m);
                const bool need_sc_dma = cfg.has_scale && !jb.use_preloaded_sc;
                if (need_sc_dma) {
                    const uint64_t sc_off = static_cast<uint64_t>(jb.h0) * D * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(jb.tr, D, D, DmaFormat::Fp32,
                                                   cfg.tag_aux, cfg.offset_scale + sc_off, tmp_addr));
                }
                if (need_tau) {
                    st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                   cfg.tag_dyn, cfg.offset_tau + static_cast<uint64_t>(jb.m) * 4ULL,
                                                   tau_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, tau_addr, tau_addr);
                    last_tau_m = jb.m;
                }

                // Overlap next tile's S2L (into nxt_s) with current tile's compute (on cur_s).
                // Note: if cfg.offset_out == cfg.offset_in (in-place), different tiles cover disjoint rows!
                st.parallel_begin();
                if (ji > 0u) {
                    store_x(jobs[ji - 1u], nxt_s);
                }
                if (ji + 1u < jobs.size()) {
                    load_x(jobs[ji + 1u], nxt_s);
                }
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, jb.tr, D, x_addr, cur_bf);
                if (cfg.has_scale) {
                    const uint32_t sc_src =
                        jb.use_preloaded_sc ? (scale_all_addr + (jb.h0 / kNpuNum) * scale_slice_b) : tmp_addr;
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, D, x_addr, x_addr, sc_src);
                }
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, D, tmp_addr, x_addr, x_addr);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, jb.tr, D, red_addr, tmp_addr);
                if (cfg.is_rms_norm) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(inv_d));
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(cfg.rms_eps));
                    emit_rsqrt_pos_fp32(st, jb.tr, 1u, red_addr, red_addr);
                } else {
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(thresh_sq));
                    emit_rsqrt_pos_fp32(st, jb.tr, 1u, red_addr, red_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(cfg.threshold));
                }
                if (cfg.has_tau) {
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, tau_addr);
                }
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, D, x_addr, x_addr, red_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tr, D, cur_bf, x_addr);
                st.parallel_end();
            }
            store_x(jobs.back(), static_cast<uint32_t>((jobs.size() - 1u) & 1u));
        } else {
            uint32_t last_tau_m = UINT32_MAX;
            for (const auto& jb : jobs) {
                load_x(jb, 0u);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, jb.tr, D, x_addr, bf_addr[0]);
                if (cfg.has_scale) {
                    if (jb.use_preloaded_sc) {
                        const uint32_t sc_src = scale_all_addr + (jb.h0 / kNpuNum) * scale_slice_b;
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, D, x_addr, x_addr, sc_src);
                    } else {
                        const uint64_t sc_off = static_cast<uint64_t>(jb.h0) * D * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(jb.tr, D, D, DmaFormat::Fp32,
                                                       cfg.tag_aux, cfg.offset_scale + sc_off, tmp_addr));
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, D, x_addr, x_addr, tmp_addr);
                    }
                }
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, D, tmp_addr, x_addr, x_addr);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, jb.tr, D, red_addr, tmp_addr);
                if (cfg.is_rms_norm) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(inv_d));
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(cfg.rms_eps));
                    emit_rsqrt_pos_fp32(st, jb.tr, 1u, red_addr, red_addr);
                } else {
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(thresh_sq));
                    emit_rsqrt_pos_fp32(st, jb.tr, 1u, red_addr, red_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, f32_bits(cfg.threshold));
                }
                if (cfg.has_tau) {
                    if (jb.m != last_tau_m) {
                        st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                       cfg.tag_dyn, cfg.offset_tau + static_cast<uint64_t>(jb.m) * 4ULL,
                                                       tau_addr));
                        if (jb.tr > 1u || max_tr > 1u) {
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, tau_addr, tau_addr);
                        }
                        last_tau_m = jb.m;
                    }
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, 1u, red_addr, red_addr, tau_addr);
                }
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, jb.tr, D, x_addr, x_addr, red_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tr, D, bf_addr[0], x_addr);
                store_x(jb, 0u);
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 2. Attention-over-Depth Residual Mixing (attn_res & cross-pass msg_query)
// ============================================================================

uint32_t emit_depth_mix_4core(MultiCoreCmdBuffer& cmd_buf, const DepthMixConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t M = cfg.M;
    const uint32_t H = cfg.hidden;
    const uint32_t S = cfg.n_states;
    const uint32_t Q = cfg.n_queries;
    if (M == 0 || H == 0 || (H % 16u) != 0 || S == 0 || S > DepthMixConfig::kMaxStates ||
        Q == 0 || Q > DepthMixConfig::kMaxQueries) {
        throw std::invalid_argument("DepthMixConfig: invalid dimensions");
    }

    const float sc = (cfg.score_scale > 0.0f) ? cfg.score_scale : (1.0f / std::sqrt(static_cast<float>(H)));
    const float inv_h = 1.0f / static_cast<float>(H);

    // Put tm <= 16 tokens across the 16 NPU lanes, width = H.
    // 1) Preload all Q queries once per core (eliminates S * num_tiles repeated query DMAs + LBc).
    // 2) Keep all S normalized FP32 states in LMEM when they fit (single-pass: zero Pass-2 DDR reads & RMSNorm!).
    // 3) Double-buffer s_bf[2] to overlap state S2L / output L2S with TIU normalize/score/accum.
    uint32_t max_tm = std::min<uint32_t>(kNpuNum, M);
    const uint32_t S_eu = align_up(S, prec_eu_elems(TiuPrec::Fp32));
    auto calc_lmem = [&](uint32_t tm, bool preload_all_q, bool single_pass, bool db_bf) {
        const uint32_t q_slots = preload_all_q ? Q : 1u;
        const uint32_t s_slots = single_pass ? S : 1u;
        const uint32_t bf_slots = db_bf ? 2u : 1u;
        uint32_t sz = 0;
        sz += bf_slots * align64(lmem_tensor_bytes(tm, H, TiuPrec::Bf16));          // s_bf[1..2]
        sz += s_slots * align64(lmem_tensor_bytes(tm, H, TiuPrec::Fp32));           // s_f_pool[1..S]
        sz += align64(lmem_tensor_bytes(tm, H, TiuPrec::Fp32));                     // tmp_f
        sz += q_slots * align64(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32));      // q_bc[1..Q]
        sz += Q * align64(lmem_tensor_bytes(tm, H, TiuPrec::Fp32));                 // out_f[Q]
        sz += Q * align64(lmem_tensor_bytes(tm, S_eu, TiuPrec::Fp32));              // scores[Q]
        sz += align64(lmem_tensor_bytes(tm, S_eu, TiuPrec::Fp32));                  // p_f
        sz += 3u * align64(lmem_tensor_bytes(tm, S_eu, TiuPrec::Fp32));             // exp_t0..2
        sz += 2u * align64(lmem_tensor_bytes(tm, 1u, TiuPrec::Fp32));               // col0, col1
        return sz;
    };
    while (max_tm > 1u && calc_lmem(max_tm, false, false, false) > kLaneSize) {
        max_tm = std::max<uint32_t>(1u, max_tm / 2u);
    }
    const bool preload_all_q = (calc_lmem(max_tm, true, false, false) <= kLaneSize);
    const bool single_pass = (S > 1u) && (calc_lmem(max_tm, preload_all_q, true, false) <= kLaneSize);
    const bool db_bf = (calc_lmem(max_tm, preload_all_q, single_pass, true) <= kLaneSize);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t s_bf_stride = align64(lmem_tensor_bytes(max_tm, H, TiuPrec::Bf16));
    const uint32_t s_bf_addr[2] = {
        alloc(s_bf_stride),
        db_bf ? alloc(s_bf_stride) : 0u,
    };
    const uint32_t s_bf_1 = db_bf ? s_bf_addr[1] : s_bf_addr[0];
    const uint32_t s_f_stride = align64(lmem_tensor_bytes(max_tm, H, TiuPrec::Fp32));
    const uint32_t s_f_base = alloc((single_pass ? S : 1u) * s_f_stride);
    const uint32_t tmp_f_addr = alloc(lmem_tensor_bytes(max_tm, H, TiuPrec::Fp32));
    const uint32_t q_bc_stride = align64(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32));
    const uint32_t q_bc_base = alloc((preload_all_q ? Q : 1u) * q_bc_stride);
    const uint32_t out_f_stride = align64(lmem_tensor_bytes(max_tm, H, TiuPrec::Fp32));
    const uint32_t out_f_base = alloc(Q * out_f_stride);
    const uint32_t sc_stride = align64(lmem_tensor_bytes(max_tm, S_eu, TiuPrec::Fp32));
    const uint32_t sc_base = alloc(Q * sc_stride);
    const uint32_t p_f_addr = alloc(lmem_tensor_bytes(max_tm, S_eu, TiuPrec::Fp32));
    const uint32_t exp_t0 = alloc(lmem_tensor_bytes(max_tm, S_eu, TiuPrec::Fp32));
    const uint32_t exp_t1 = alloc(lmem_tensor_bytes(max_tm, S_eu, TiuPrec::Fp32));
    const uint32_t exp_t2 = alloc(lmem_tensor_bytes(max_tm, S_eu, TiuPrec::Fp32));
    const uint32_t col0 = alloc(lmem_tensor_bytes(max_tm, 1u, TiuPrec::Fp32));
    const uint32_t col1 = alloc(lmem_tensor_bytes(max_tm, 1u, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("DepthMix LMEM overflow: " + std::to_string(peak_lmem));
    }

    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_rows_cores(M, num_cores, m_start, m_len);

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        if (preload_all_q) {
            for (uint32_t q = 0; q < Q; ++q) {
                const uint32_t q_dst = q_bc_base + q * q_bc_stride;
                const uint64_t qoff = cfg.offset_query + static_cast<uint64_t>(q) * H * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_aux, qoff, q_dst));
                if (max_tm > 1u) {
                    emit_lane_bcast(st, TiuPrec::Fp32, H, q_dst, q_dst);
                }
            }
        }

        for (uint32_t lm = 0; lm < m_len[c]; lm += max_tm) {
            const uint32_t tm = std::min(max_tm, m_len[c] - lm);
            const uint32_t m_abs = m_start[c] + lm;

            auto load_state_bf = [&](uint32_t s, uint32_t bf_dst) {
                const uint64_t off = cfg.state_offsets[s] + static_cast<uint64_t>(m_abs) * H * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, H, H, DmaFormat::Bf16, cfg.tag_act, off, bf_dst));
            };
            auto norm_state_from_bf = [&](uint32_t s, uint32_t bf_src, uint32_t f_dst, bool allow_save) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, f_dst, bf_src);
                if (!cfg.state_is_normed[s]) {
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f_addr, f_dst, f_dst);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, H, col0, tmp_f_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, col0, col0, f32_bits(inv_h));
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, col0, col0, f32_bits(cfg.rms_eps));
                    emit_rsqrt_pos_fp32(st, tm, 1u, col0, col0);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, f_dst, f_dst, col0);
                    if (allow_save && static_cast<int32_t>(s) == cfg.save_norm_state_idx) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, bf_src, f_dst);
                        const uint64_t soff = cfg.save_norm_out_offset + static_cast<uint64_t>(m_abs) * H * 2ULL;
                        st.emit_dma_tensor(make_l2s_2d(tm, H, H, DmaFormat::Bf16, bf_src, cfg.tag_act, soff));
                    }
                }
            };
            auto score_state = [&](uint32_t s, uint32_t f_src) {
                for (uint32_t q = 0; q < Q; ++q) {
                    const uint32_t q_src = preload_all_q ? (q_bc_base + q * q_bc_stride) : q_bc_base;
                    if (!preload_all_q) {
                        const uint64_t qoff = cfg.offset_query + static_cast<uint64_t>(q) * H * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_aux, qoff, q_src));
                        if (tm > 1u) {
                            emit_lane_bcast(st, TiuPrec::Fp32, H, q_src, q_src);
                        }
                    }
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f_addr, f_src, q_src);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, H, col0, tmp_f_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, col0, col0, f32_bits(sc));

                    ArDesc cp;
                    cp.tsk_eu_typ = ArEuType::Copy;
                    cp.tsk_opd_num = 1;
                    cp.opt_res0_prec = TiuPrec::Fp32;
                    cp.opt_opd0_prec = TiuPrec::Fp32;
                    cp.short_res0_str = ShortStride::UserStride;
                    cp.short_opd0_str = ShortStride::AlignEu;
                    cp.res0_n = 1;
                    cp.res0_c = static_cast<uint16_t>(tm);
                    cp.res0_h = 1;
                    cp.res0_w = 1;
                    cp.res0_c_str = S_eu;
                    cp.res0_h_str = S_eu;
                    cp.res0_w_str = 1;
                    cp.res0_addr = sc_base + q * sc_stride + s * 4u;
                    cp.opd0_addr = col0;
                    st.emit_ar(cp);
                }
            };

            // Pass 1: normalize & score states[0..S-1] with double-buffered S2L overlap
            if (db_bf && preload_all_q) {
                load_state_bf(0u, s_bf_addr[0]);
                for (uint32_t s = 0; s < S; ++s) {
                    const uint32_t cur_bf = (s & 1u) ? s_bf_1 : s_bf_addr[0];
                    const uint32_t nxt_bf = (s & 1u) ? s_bf_addr[0] : s_bf_1;
                    const uint32_t f_dst = single_pass ? (s_f_base + s * s_f_stride) : s_f_base;
                    const bool save_this = (!cfg.state_is_normed[s] && static_cast<int32_t>(s) == cfg.save_norm_state_idx);
                    if (save_this) {
                        norm_state_from_bf(s, cur_bf, f_dst, /*allow_save=*/true);
                        st.parallel_begin();
                        if (s + 1u < S) load_state_bf(s + 1u, nxt_bf);
                        score_state(s, f_dst);
                        st.parallel_end();
                    } else {
                        st.parallel_begin();
                        if (s + 1u < S) load_state_bf(s + 1u, nxt_bf);
                        norm_state_from_bf(s, cur_bf, f_dst, /*allow_save=*/false);
                        score_state(s, f_dst);
                        st.parallel_end();
                    }
                }
            } else {
                for (uint32_t s = 0; s < S; ++s) {
                    const uint32_t f_dst = single_pass ? (s_f_base + s * s_f_stride) : s_f_base;
                    load_state_bf(s, s_bf_addr[0]);
                    norm_state_from_bf(s, s_bf_addr[0], f_dst, /*allow_save=*/true);
                    score_state(s, f_dst);
                }
            }

            // Softmax over s in [0..S) for each query q, storing probabilities back into scores[q]
            for (uint32_t q = 0; q < Q; ++q) {
                const uint32_t sc_q = sc_base + q * sc_stride;
                if (S == 1u) {
                    ArDesc one;
                    one.tsk_eu_typ = ArEuType::Copy;
                    one.tsk_opd_num = 1;
                    one.opt_opd0_const = 1;
                    one.opt_res0_prec = TiuPrec::Fp32;
                    one.opt_opd0_prec = TiuPrec::Fp32;
                    one.res0_n = 1;
                    one.res0_c = static_cast<uint16_t>(tm);
                    one.res0_h = 1;
                    one.res0_w = 1;
                    one.res0_addr = sc_q;
                    one.opd0_addr = f32_bits(1.0f);
                    st.emit_ar(one);
                } else {
                    emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, tm, S, col0, sc_q);
                    emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, tm, S, p_f_addr, sc_q, col0);
                    emit_lmem_fp32_exp(st, tm, S, p_f_addr, p_f_addr, exp_t0, exp_t1, exp_t2);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, S, col1, p_f_addr);
                    emit_rcp_pos_fp32(st, tm, 1u, col1, col1);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, S, sc_q, p_f_addr, col1);
                }
            }

            // Pass 2: weighted sum out_f[q] = sum_s prob[q, s] * norm(state[s])
            auto accum_state = [&](uint32_t s, uint32_t f_src) {
                for (uint32_t q = 0; q < Q; ++q) {
                    const uint32_t sc_q = sc_base + q * sc_stride;
                    const uint32_t out_q = out_f_base + q * out_f_stride;
                    ArDesc cp;
                    cp.tsk_eu_typ = ArEuType::Copy;
                    cp.tsk_opd_num = 1;
                    cp.opt_res0_prec = TiuPrec::Fp32;
                    cp.opt_opd0_prec = TiuPrec::Fp32;
                    cp.short_res0_str = ShortStride::AlignEu;
                    cp.short_opd0_str = ShortStride::UserStride;
                    cp.res0_n = 1;
                    cp.res0_c = static_cast<uint16_t>(tm);
                    cp.res0_h = 1;
                    cp.res0_w = 1;
                    cp.opd0_c_str = S_eu;
                    cp.opd0_h_str = S_eu;
                    cp.opd0_w_str = 1;
                    cp.res0_addr = col0;
                    cp.opd0_addr = sc_q + s * 4u;
                    st.emit_ar(cp);

                    if (s == 0u) {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, out_q, f_src, col0);
                    } else {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f_addr, f_src, col0);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, H, out_q, out_q, tmp_f_addr);
                    }
                }
            };

            if (single_pass || S == 1u) {
                for (uint32_t s = 0; s < S; ++s) {
                    const uint32_t f_src = single_pass ? (s_f_base + s * s_f_stride) : s_f_base;
                    accum_state(s, f_src);
                }
            } else if (db_bf) {
                load_state_bf(0u, s_bf_addr[0]);
                for (uint32_t s = 0; s < S; ++s) {
                    const uint32_t cur_bf = (s & 1u) ? s_bf_1 : s_bf_addr[0];
                    const uint32_t nxt_bf = (s & 1u) ? s_bf_addr[0] : s_bf_1;
                    st.parallel_begin();
                    if (s + 1u < S) load_state_bf(s + 1u, nxt_bf);
                    norm_state_from_bf(s, cur_bf, s_f_base, /*allow_save=*/false);
                    accum_state(s, s_f_base);
                    st.parallel_end();
                }
            } else {
                for (uint32_t s = 0; s < S; ++s) {
                    load_state_bf(s, s_bf_addr[0]);
                    norm_state_from_bf(s, s_bf_addr[0], s_f_base, /*allow_save=*/false);
                    accum_state(s, s_f_base);
                }
            }

            // Store outputs out[q] BF16 (overlapped with Cast via double-buffered s_bf)
            if (db_bf && Q > 1u) {
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, s_bf_addr[0], out_f_base);
                for (uint32_t q = 0; q < Q; ++q) {
                    const uint32_t cur_bf = (q & 1u) ? s_bf_1 : s_bf_addr[0];
                    const uint32_t nxt_bf = (q & 1u) ? s_bf_addr[0] : s_bf_1;
                    const uint64_t ooff = cfg.out_offsets[q] + static_cast<uint64_t>(m_abs) * H * 2ULL;
                    st.parallel_begin();
                    st.emit_dma_tensor(make_l2s_2d(tm, H, H, DmaFormat::Bf16, cur_bf, cfg.tag_act, ooff));
                    if (q + 1u < Q) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, nxt_bf,
                                     out_f_base + (q + 1u) * out_f_stride);
                    }
                    st.parallel_end();
                }
            } else {
                for (uint32_t q = 0; q < Q; ++q) {
                    const uint32_t out_q = out_f_base + q * out_f_stride;
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, s_bf_addr[0], out_q);
                    const uint64_t ooff = cfg.out_offsets[q] + static_cast<uint64_t>(m_abs) * H * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(tm, H, H, DmaFormat::Bf16, s_bf_addr[0], cfg.tag_act, ooff));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 3. Low-Rank Loop Controller Blend: (1 - tanh(forget)) * cur + tanh(gain) * msg
// ============================================================================

uint32_t emit_loop_control_blend_4core(MultiCoreCmdBuffer& cmd_buf, const LoopControlBlendConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t M = cfg.M;
    const uint32_t H = cfg.hidden;
    if (M == 0 || H == 0 || (H % (num_cores * kNpuNum)) != 0) {
        throw std::invalid_argument("LoopControlBlendConfig: invalid dimensions");
    }

    const uint32_t H_core = H / num_cores;
    const uint32_t w_lane = H_core / kNpuNum;
    const uint32_t row_f32_b = align_up(w_lane, prec_eu_elems(TiuPrec::Fp32)) * 4u;
    const uint32_t row_bf16_b = align_up(w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;

    uint32_t t_blk = std::min<uint32_t>(M, 32u);
    auto calc = [&](uint32_t tb, bool db) {
        return (db ? 2u : 1u) * align64(tb * row_bf16_b) + 7u * align64(tb * row_f32_b);
    };
    while (t_blk > 1u && calc(t_blk, false) > kLaneSize) {
        t_blk = std::max<uint32_t>(1u, t_blk / 2u);
    }
    const bool use_db = (calc(t_blk, true) <= kLaneSize);
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_a = alloc(t_blk * row_bf16_b);
    const uint32_t bf_b = use_db ? alloc(t_blk * row_bf16_b) : bf_a;
    const uint32_t f_out = alloc(t_blk * row_f32_b);
    const uint32_t f_a = alloc(t_blk * row_f32_b);
    const uint32_t f_b = alloc(t_blk * row_f32_b);
    const uint32_t t0 = alloc(t_blk * row_f32_b);
    const uint32_t t1 = alloc(t_blk * row_f32_b);
    const uint32_t t2 = alloc(t_blk * row_f32_b);
    const uint32_t t3 = alloc(t_blk * row_f32_b);
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("LoopControlBlend LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        const uint32_t ch_base = c * H_core;
        for (uint32_t m0 = 0; m0 < M; m0 += t_blk) {
            const uint32_t tb = std::min(t_blk, M - m0);
            const uint64_t boff = (static_cast<uint64_t>(m0) * H + ch_base) * 2ULL;

            if (use_db) {
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_forget_pre + boff, bf_a));
                st.parallel_begin();
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_cur + boff, bf_b));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_a, bf_a, tb);
                emit_lmem_fp32_tanh(st, tb * kNpuNum, w_lane, f_a, f_a, t0, t1, t2, t3);
                st.parallel_end();

                st.parallel_begin();
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_gain_pre + boff, bf_a));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_b, bf_b, tb);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_a, f_b, tb);
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, kNpuNum, w_lane, f_out, f_b, f_a, tb);
                st.parallel_end();

                st.parallel_begin();
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_msg + boff, bf_b));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_a, bf_a, tb);
                emit_lmem_fp32_tanh(st, tb * kNpuNum, w_lane, f_a, f_a, t0, t1, t2, t3);
                st.parallel_end();

                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_b, bf_b, tb);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_a, f_b, tb);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, f_out, f_out, f_a, tb);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf_a, f_out, tb);
                st.emit_dma_tensor(make_l2s_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              bf_a, cfg.tag_act, cfg.offset_out + boff));
            } else {
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_forget_pre + boff, bf_a));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_a, bf_a, tb);
                emit_lmem_fp32_tanh(st, tb * kNpuNum, w_lane, f_a, f_a, t0, t1, t2, t3);
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_cur + boff, bf_a));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_b, bf_a, tb);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_a, f_b, tb);
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, kNpuNum, w_lane, f_out, f_b, f_a, tb);

                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_gain_pre + boff, bf_a));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_a, bf_a, tb);
                emit_lmem_fp32_tanh(st, tb * kNpuNum, w_lane, f_a, f_a, t0, t1, t2, t3);
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              cfg.tag_act, cfg.offset_msg + boff, bf_a));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_b, bf_a, tb);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_a, f_b, tb);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, f_out, f_out, f_a, tb);

                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf_a, f_out, tb);
                st.emit_dma_tensor(make_l2s_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              bf_a, cfg.tag_act, cfg.offset_out + boff));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 4. Residual Causal Short Convolution (+ optional dynamic per-head taps)
// ============================================================================

bool validate_residual_shortconv_config(const ResidualShortConvConfig& cfg,
                                        uint32_t num_cores,
                                        std::string* err) {
    auto fail = [&](const char* msg) {
        if (err) *err = msg;
        return false;
    };
    if (!CoreTopology::is_supported_width(num_cores)) {
        return fail("ResidualShortConvConfig: unsupported num_cores");
    }
    const uint32_t C = cfg.channels;
    const uint32_t K = cfg.conv_kernel;
    if (C == 0 || (C % (num_cores * kNpuNum)) != 0 || K < 2u || K > 8u ||
        cfg.n_seqs == 0 || cfg.n_seq_tokens == 0) {
        return fail("ResidualShortConvConfig: invalid dimensions");
    }
    if (cfg.has_dynamic) {
        if (cfg.n_dyn_heads == 0 || (C % cfg.n_dyn_heads) != 0 ||
            (cfg.n_dyn_heads % num_cores) != 0 || ((C / cfg.n_dyn_heads) % kNpuNum) != 0) {
            return fail("ResidualShortConvConfig: invalid dynamic head layout");
        }
        const uint32_t dyn_width = cfg.n_dyn_heads * K;
        if (cfg.dyn_stride != 0u && cfg.dyn_stride < dyn_width) {
            return fail("ResidualShortConvConfig: dyn_stride < n_dyn_heads * conv_kernel");
        }
    }
    return true;
}

uint32_t emit_residual_shortconv_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualShortConvConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    std::string err;
    if (!validate_residual_shortconv_config(cfg, num_cores, &err)) {
        throw std::invalid_argument(err);
    }
    const uint32_t C = cfg.channels;
    const uint32_t K = cfg.conv_kernel;

    const uint32_t d_conv = K - 1u;
    const uint32_t C_core = C / num_cores;
    const uint32_t w_lane = C_core / kNpuNum;
    const uint32_t w_eu_f32 = align_up(w_lane, prec_eu_elems(TiuPrec::Fp32));
    const uint32_t row_f32_b = w_eu_f32 * 4u;
    const uint32_t row_bf16_b = align_up(w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;
    const float out_sc = (cfg.out_scale > 0.0f)
                             ? cfg.out_scale
                             : (1.0f / std::sqrt(static_cast<float>((cfg.has_dynamic ? 2u : 1u) * K + 1u)));

    const uint32_t heads_per_core = cfg.has_dynamic ? (cfg.n_dyn_heads / num_cores) : 1u;
    const uint32_t seg_ch = C_core / heads_per_core;
    const uint32_t seg_w_lane = seg_ch / kNpuNum;
    const uint32_t seg_w_eu_f32 = align_up(seg_w_lane, prec_eu_elems(TiuPrec::Fp32));
    const uint32_t seg_row_f32_b = seg_w_eu_f32 * 4u;
    const uint32_t seg_row_bf16_b = align_up(seg_w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;
    const uint32_t dyn_k_eu_bf = align_up(K, eu_elems(DmaFormat::Bf16));
    const uint32_t dyn_k_eu_f32 = align_up(K, prec_eu_elems(TiuPrec::Fp32));

    uint32_t t_blk = std::min<uint32_t>(cfg.n_seq_tokens, 64u);
    auto calc_lmem = [&](uint32_t tb) {
        uint32_t sz = 0;
        sz += align64(K * seg_row_f32_b);              // conv_w [K, 16, seg_w_lane]
        sz += align64((d_conv + tb) * seg_row_f32_b);  // x_win [d_conv + tb, 16, seg_w_lane]
        sz += align64(tb * seg_row_bf16_b);            // bf_tmp
        sz += align64(tb * seg_row_f32_b);             // acc
        sz += align64(tb * seg_row_f32_b);             // f_tmp
        if (cfg.has_dynamic) {
            // Batched [tb, 1, 1, K] BF16 on lane 0 -> [tb, 16, 1, K] FP32 across all 16 lanes!
            sz += align64(tb * dyn_k_eu_bf * 2u);      // dyn_bf [tb, 1, 1, K]
            sz += align64(tb * dyn_k_eu_f32 * 4u);     // dyn_f_bc [tb, 16, 1, K]
        }
        return sz;
    };
    while (t_blk > 1u && calc_lmem(t_blk) > kLaneSize) {
        t_blk = std::max<uint32_t>(1u, t_blk / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t w_lmem = alloc(K * seg_row_f32_b);
    const uint32_t x_win = alloc((d_conv + t_blk) * seg_row_f32_b);
    const uint32_t bf_tmp = alloc(t_blk * seg_row_bf16_b);
    const uint32_t acc_lmem = alloc(t_blk * seg_row_f32_b);
    const uint32_t f_tmp = alloc(t_blk * seg_row_f32_b);
    const uint32_t dyn_bf = cfg.has_dynamic ? alloc(t_blk * dyn_k_eu_bf * 2u) : 0u;
    const uint32_t dyn_f_bc = cfg.has_dynamic ? alloc(t_blk * dyn_k_eu_f32 * 4u) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("ResidualShortConv LMEM overflow: " + std::to_string(peak_lmem));
    }
    (void)row_f32_b;
    (void)row_bf16_b;

    const uint32_t dyn_stride =
        cfg.has_dynamic ? ((cfg.dyn_stride != 0u) ? cfg.dyn_stride : (cfg.n_dyn_heads * K)) : 0u;

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        for (uint32_t hs = 0; hs < heads_per_core; ++hs) {
            const uint32_t head_abs = c * heads_per_core + hs;
            const uint32_t ch_base = c * C_core + hs * seg_ch;

            st.emit_dma_tensor(make_s2l_3d_16lane_strided(
                K, seg_w_lane, C, DmaFormat::Fp32,
                cfg.tag_aux, cfg.offset_conv_w + static_cast<uint64_t>(ch_base) * 4ULL, w_lmem));

            for (uint32_t s = 0; s < cfg.n_seqs; ++s) {
                const uint64_t state_off =
                    cfg.offset_conv_state + static_cast<uint64_t>(s) * cfg.conv_state_slot_stride +
                    static_cast<uint64_t>(ch_base) * 4ULL;
                if (cfg.has_state) {
                    st.emit_dma_tensor(make_s2l_3d_16lane_strided(
                        d_conv, seg_w_lane, C, DmaFormat::Fp32,
                        cfg.tag_conv_state, state_off, x_win));
                } else {
                    emit_ar_zero_f32(st, kNpuNum, seg_w_lane, x_win, d_conv);
                }

                const uint32_t seq_tok_base = s * cfg.n_seq_tokens;
                for (uint32_t t0 = 0; t0 < cfg.n_seq_tokens; t0 += t_blk) {
                    const uint32_t tb = std::min(t_blk, cfg.n_seq_tokens - t0);
                    const uint32_t m_abs = seq_tok_base + t0;
                    const uint64_t x_off = cfg.offset_in + (static_cast<uint64_t>(m_abs) * C + ch_base) * 2ULL;
                    const uint64_t y_off = cfg.offset_out + (static_cast<uint64_t>(m_abs) * C + ch_base) * 2ULL;

                    // Load cur [tb, 16, seg_w_lane] BF16 -> FP32 into x_win[d_conv .. d_conv + tb - 1]
                    st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, seg_w_lane, C, DmaFormat::Bf16,
                                                                  cfg.tag_act, x_off, bf_tmp));
                    const uint32_t x_cur_addr = x_win + d_conv * seg_row_f32_b;
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, seg_w_lane, x_cur_addr, bf_tmp, tb);

                    // Static depthwise causal conv: acc[t] = sum_{k=0}^{K-1} x_win[t + k] * w[k]
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t src_win = x_win + k * seg_row_f32_b;
                        const uint32_t tap_w = w_lmem + k * seg_row_f32_b;
                        ArDesc mul;
                        mul.tsk_eu_typ = ArEuType::Mul;
                        mul.tsk_opd_num = 2;
                        mul.opt_res0_prec = TiuPrec::Fp32;
                        mul.opt_opd0_prec = TiuPrec::Fp32;
                        mul.opt_opd1_prec = TiuPrec::Fp32;
                        mul.short_res0_str = ShortStride::AlignEu;
                        mul.short_opd0_str = ShortStride::AlignEu;
                        mul.short_opd1_str = ShortStride::UserStride;
                        mul.opd1_n_str = 0;
                        mul.opd1_c_str = seg_w_eu_f32;
                        mul.opd1_h_str = 0;
                        mul.opd1_w_str = 1;
                        mul.res0_n = static_cast<uint16_t>(tb);
                        mul.res0_c = static_cast<uint16_t>(kNpuNum);
                        mul.res0_w = static_cast<uint16_t>(seg_w_lane);
                        mul.res0_addr = (k == 0u) ? acc_lmem : f_tmp;
                        mul.opd0_addr = src_win;
                        mul.opd1_addr = tap_w;
                        st.emit_ar(mul);
                        if (k > 0u) {
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, seg_w_lane,
                                        acc_lmem, acc_lmem, f_tmp, tb);
                        }
                    }

                    // Dynamic input-dependent per-head taps (batched across all tb tokens!):
                    //   Load [tb, 1, 1, K] BF16 in ONE DMA -> Cast FP32 -> Broadcast across 16 lanes ->
                    //   Vectorized K-lag Mul+Add across all tb tokens in K ops instead of tb*K ops!
                    if (cfg.has_dynamic) {
                        const uint64_t doff = cfg.offset_dynamic +
                            (static_cast<uint64_t>(m_abs) * dyn_stride +
                             static_cast<uint64_t>(head_abs) * K) * 2ULL;
                        DmaTensorDesc dd;
                        dd.stride_enable = 1;
                        dd.src_data_format = DmaFormat::Bf16;
                        dd.src_nsize = static_cast<uint16_t>(tb);
                        dd.src_csize = 1;
                        dd.src_hsize = 1;
                        dd.src_wsize = static_cast<uint16_t>(K);
                        dd.src_nstride = dyn_stride;
                        dd.src_cstride = dyn_stride;
                        dd.src_hstride = dyn_stride;
                        dd.src_wstride = 1;
                        dd.dst_nsize = static_cast<uint16_t>(tb);
                        dd.dst_csize = 1;
                        dd.dst_hsize = 1;
                        dd.dst_wsize = static_cast<uint16_t>(K);
                        dd.dst_nstride = dyn_k_eu_bf;
                        dd.dst_cstride = dyn_k_eu_bf;
                        dd.dst_hstride = dyn_k_eu_bf;
                        dd.dst_wstride = 1;
                        dd.src_addr = make_tagged_addr(cfg.tag_act, doff);
                        dd.dst_addr = make_lmem_dma_addr(dyn_bf);
                        st.emit_dma_tensor(dd);

                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, K, dyn_f_bc, dyn_bf, tb);
                        CwBcDesc bc;
                        bc.tsk_eu_typ = CwBcEuType::LBc;
                        bc.opt_res0_prec = TiuPrec::Fp32;
                        bc.res0_n = static_cast<uint16_t>(tb);
                        bc.res0_c = kNpuNum;
                        bc.res0_h = 1;
                        bc.res0_w = static_cast<uint16_t>(K);
                        bc.opd0_c = 1;
                        bc.opd0_w = static_cast<uint16_t>(K);
                        bc.res0_addr = dyn_f_bc;
                        bc.opd0_addr = dyn_f_bc;
                        st.emit_cw_bc(bc);

                        for (uint32_t lag = 0; lag < K; ++lag) {
                            const uint32_t src_win = x_win + (K - 1u - lag) * seg_row_f32_b;
                            ArDesc mul;
                            mul.tsk_eu_typ = ArEuType::Mul;
                            mul.tsk_opd_num = 2;
                            mul.opt_res0_prec = TiuPrec::Fp32;
                            mul.opt_opd0_prec = TiuPrec::Fp32;
                            mul.opt_opd1_prec = TiuPrec::Fp32;
                            mul.short_res0_str = ShortStride::AlignEu;
                            mul.short_opd0_str = ShortStride::AlignEu;
                            mul.short_opd1_str = ShortStride::UserStride;
                            mul.opd1_n_str = dyn_k_eu_f32;
                            mul.opd1_c_str = dyn_k_eu_f32;
                            mul.opd1_h_str = 0;
                            mul.opd1_w_str = 0;
                            mul.res0_n = static_cast<uint16_t>(tb);
                            mul.res0_c = static_cast<uint16_t>(kNpuNum);
                            mul.res0_h = 1;
                            mul.res0_w = static_cast<uint16_t>(seg_w_lane);
                            mul.res0_addr = f_tmp;
                            mul.opd0_addr = src_win;
                            mul.opd1_addr = dyn_f_bc + lag * 4u;
                            st.emit_ar(mul);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, seg_w_lane,
                                        acc_lmem, acc_lmem, f_tmp, tb);
                        }
                    }

                    // Residual + scale: out = out_sc * (cur + acc)
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, seg_w_lane,
                                acc_lmem, acc_lmem, x_cur_addr, tb);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, seg_w_lane,
                                  acc_lmem, acc_lmem, f32_bits(out_sc), tb);

                    if (cfg.fuse_residual_add) {
                        const uint64_t roff = cfg.offset_residual +
                            (static_cast<uint64_t>(m_abs) * C + ch_base) * 2ULL;
                        st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, seg_w_lane, C, DmaFormat::Bf16,
                                                                      cfg.tag_act, roff, bf_tmp));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, seg_w_lane, f_tmp, bf_tmp, tb);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, seg_w_lane,
                                    acc_lmem, acc_lmem, f_tmp, tb);
                    }

                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, seg_w_lane, bf_tmp, acc_lmem, tb);

                    // Overlap storing y while shifting last d_conv rows of x_win to x_win[0..d_conv-1]
                    const bool more = (t0 + tb < cfg.n_seq_tokens);
                    const uint32_t tail_src = x_win + tb * seg_row_f32_b;
                    st.parallel_begin();
                    st.emit_dma_tensor(make_l2s_3d_16lane_strided(tb, seg_w_lane, C, DmaFormat::Bf16,
                                                                  bf_tmp, cfg.tag_act, y_off));
                    if (more || cfg.has_state) {
                        for (uint32_t j = 0; j < d_conv; ++j) {
                            emit_ar_copy(st, TiuPrec::Fp32, kNpuNum, seg_w_lane,
                                         x_win + j * seg_row_f32_b,
                                         tail_src + j * seg_row_f32_b, 1u);
                        }
                    }
                    st.parallel_end();
                }

                if (cfg.has_state) {
                    st.emit_dma_tensor(make_l2s_3d_16lane_strided(
                        d_conv, seg_w_lane, C, DmaFormat::Fp32,
                        x_win, cfg.tag_conv_state, state_off));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 5. NoPE GQA Online FlashAttention + Indexed Relative Bias + Zero Sink + Gate
// ============================================================================

namespace {

uint32_t calc_rel_bias_fa_lmem(uint32_t bq, uint32_t gqa_grp, uint32_t B_kv,
                               uint32_t D, uint32_t R, uint32_t rel_bins,
                               bool use_rel_tbl_hoist, bool gqa_pack_m1) {
    const uint32_t B_rb = 256u;
    const uint32_t row_c = gqa_pack_m1 ? gqa_grp : bq;
    const uint32_t n_q_slots = gqa_pack_m1 ? 1u : gqa_grp;
    uint32_t cur = 0;
    auto add = [&](uint32_t sz) { cur += align64(sz); };
    add(n_q_slots * align64(lmem_tensor_bytes(row_c, D, TiuPrec::Bf16))); // q_bf[n_q_slots]
    add(2u * align64(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)));         // k_blk_bf[2]
    add(2u * align64(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)));         // v_blk_bf[2]
    add(lmem_tensor_bytes(row_c, R, TiuPrec::Bf16));                      // r_bf
    if (!use_rel_tbl_hoist) {
        add(lmem_tensor_bytes(row_c, R, TiuPrec::Fp32));                  // r_f32
    }
    add(lmem_tensor_bytes(row_c, 1u, TiuPrec::Bf16));                     // sink_bf
    add(n_q_slots * align64(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32)));// sink_f32[n_q_slots]
    if (use_rel_tbl_hoist) {
        add(lmem_tensor_bytes(rel_bins, R, TiuPrec::Bf16));               // rel_bias_tbl_bf
        add(lmem_tensor_bytes(row_c, std::min(B_rb, rel_bins), TiuPrec::Fp32)); // rel_tbl_blk_f32
    } else {
        add(2u * align64(lmem_tensor_bytes(row_c, B_kv * R, TiuPrec::Bf16))); // rb_bf[2]
        add(lmem_tensor_bytes(row_c, B_kv * R, TiuPrec::Fp32));           // rb_f32
    }
    add(2u * align64(lmem_tensor_bytes(row_c, B_kv, TiuPrec::Fp32)));     // rb_s[2]
    add(lmem_tensor_bytes(gqa_pack_m1 ? kNpuNum : row_c, B_kv, TiuPrec::Fp32)); // mask_f32
    add(lmem_tensor_bytes(row_c, B_kv, TiuPrec::Fp32));                   // s_f32
    add(lmem_tensor_bytes(row_c, B_kv, TiuPrec::Fp32));                   // p_f32
    add(lmem_tensor_bytes(row_c, B_kv, TiuPrec::Bf16));                   // s_bf
    add(n_q_slots * align64(lmem_tensor_bytes(row_c, D, TiuPrec::Fp32))); // o_acc[n_q_slots]
    add(lmem_tensor_bytes(row_c, D, TiuPrec::Fp32));                      // pv_f32
    add(lmem_tensor_bytes(row_c, D, TiuPrec::Fp32));                      // gate_f32
    add(4u * align64(lmem_tensor_bytes(row_c, std::max(B_kv, D), TiuPrec::Fp32))); // exp_t0..3
    add(n_q_slots * align64(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32))); // m_prev[n_q_slots]
    add(n_q_slots * align64(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32))); // m_new[n_q_slots]
    add(n_q_slots * align64(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32))); // l_prev[n_q_slots]
    add(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32));                      // m_blk
    add(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32));                      // l_blk
    add(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32));                      // alpha
    add(3u * align64(lmem_tensor_bytes(row_c, 1u, TiuPrec::Fp32)));        // col_t0..2
    return cur;
}

} // namespace

uint32_t rel_bias_fa_recommended_bq(uint32_t n_tps, uint32_t gqa_ratio,
                                    uint32_t head_dim, uint32_t n_rel, uint32_t rel_bins) {
    if (n_tps <= 1u) return 1u;
    if (n_tps <= kNpuNum) return n_tps;
    const uint32_t g_try = std::min<uint32_t>(std::max<uint32_t>(1u, gqa_ratio), 4u);
    const bool hoist = (rel_bins <= 2048u);
    for (uint32_t cand : {128u, 64u, 32u, 16u}) {
        const uint32_t bq = std::min(cand, n_tps);
        if (calc_rel_bias_fa_lmem(bq, g_try, 64u, head_dim, n_rel, rel_bins, hoist, false) <= kLaneSize) {
            return bq;
        }
    }
    return std::min<uint32_t>(kNpuNum, n_tps);
}

uint32_t rel_bias_fa_recommended_gqa_group(uint32_t n_tps, uint32_t gqa_ratio,
                                           uint32_t head_dim, uint32_t n_rel, uint32_t rel_bins,
                                           uint32_t num_cores, uint32_t n_kv_heads) {
    if (n_kv_heads < num_cores || gqa_ratio <= 1u) return 1u;
    if (n_tps == 1u) {
        return (gqa_ratio <= kNpuNum) ? gqa_ratio : 1u;
    }
    const uint32_t bq = rel_bias_fa_recommended_bq(n_tps, gqa_ratio, head_dim, n_rel, rel_bins);
    const bool hoist = (rel_bins <= 2048u);
    uint32_t g = std::min<uint32_t>(gqa_ratio, 4u);
    while (g > 1u && calc_rel_bias_fa_lmem(bq, g, 64u, head_dim, n_rel, rel_bins, hoist, false) > kLaneSize) {
        g--;
    }
    return g;
}

uint32_t emit_rel_bias_fa_4core(MultiCoreCmdBuffer& cmd_buf, const RelBiasFaConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t M = cfg.M;
    const uint32_t n_streams = std::max<uint32_t>(1u, cfg.n_streams);
    const uint32_t Hq = cfg.n_heads;
    const uint32_t Hkv = cfg.n_kv_heads;
    const uint32_t D = cfg.head_dim;
    const uint32_t R = cfg.n_rel;
    const uint32_t kv_bucket = cfg.kv_bucket;
    if (M == 0 || (M % n_streams) != 0 || Hq == 0 || Hkv == 0 || (Hq % Hkv) != 0 ||
        D == 0 || (D % 16u) != 0 || R == 0 || (R % 16u) != 0 ||
        kv_bucket == 0 || (kv_bucket % 64u) != 0 || cfg.rel_bins == 0) {
        throw std::invalid_argument("RelBiasFaConfig: invalid dimensions");
    }

    const uint32_t n_tps = M / n_streams;
    const uint32_t gqa_ratio = Hq / Hkv;
    const uint32_t q_dim = Hq * D;
    const uint32_t kv_dim = Hkv * D;
    const uint32_t r_dim = Hq * R;
    const float attn_scale = (cfg.attn_scale > 0.0f) ? cfg.attn_scale : (1.0f / std::sqrt(static_cast<float>(D)));
    const uint64_t kv_head_stride_b = static_cast<uint64_t>(cfg.max_seq) * D * 2ULL;

    // Partition KV heads across cores (and corresponding Q heads)
    std::vector<uint32_t> core_kv_heads[kCoreNum];
    std::vector<uint32_t> core_q_heads[kCoreNum];
    const bool local_kv_ownership = (Hkv >= num_cores);
    if (local_kv_ownership) {
        for (uint32_t kh = 0; kh < Hkv; ++kh) {
            const uint32_t c = (kh * num_cores) / Hkv;
            core_kv_heads[c].push_back(kh);
            for (uint32_t g = 0; g < gqa_ratio; ++g) {
                core_q_heads[c].push_back(kh * gqa_ratio + g);
            }
        }
    } else {
        for (uint32_t kh = 0; kh < Hkv; ++kh) core_kv_heads[kh % num_cores].push_back(kh);
        for (uint32_t qh = 0; qh < Hq; ++qh) core_q_heads[(qh * num_cores) / Hq].push_back(qh);
    }

    const uint32_t B_kv = 64u;
    const uint32_t num_kv_blocks = kv_bucket / B_kv;
    const uint32_t B_rb = 256u;

    // Determine GQA packing (M=1/CB n_tps==1) vs GQA-shared wide B_q (Prefill n_tps>1).
    const bool use_gqa_pack_m1 = (n_tps == 1u) && local_kv_ownership &&
                                 (gqa_ratio > 1u) && (gqa_ratio <= kNpuNum);
    uint32_t B_q = (cfg.plan_bq > 0u) ? std::min(cfg.plan_bq, n_tps)
                                      : rel_bias_fa_recommended_bq(n_tps, gqa_ratio, D, R, cfg.rel_bins);
    if (use_gqa_pack_m1) B_q = 1u;

    uint32_t G_grp = 1u;
    if (use_gqa_pack_m1) {
        G_grp = gqa_ratio;
    } else if (local_kv_ownership && gqa_ratio > 1u) {
        G_grp = std::min<uint32_t>(gqa_ratio, 4u);
    }

    const uint64_t rel_bins_stride_max = align_up_sz(cfg.rel_bins, 64u);
    auto hoist_fits_scratch = [&](uint32_t bq, uint32_t grp, bool pack_m1) {
        if (cfg.offset_rel_tbl_scratch == UINT64_MAX || cfg.rel_bins > 2048u) return false;
        const uint64_t need = pack_m1
                                  ? (static_cast<uint64_t>(grp) * rel_bins_stride_max * 4ULL)
                                  : (static_cast<uint64_t>(grp) * bq * rel_bins_stride_max * 4ULL);
        // Also support legacy tight stride (bq * rel_bins * 4ULL) when grp == 1 and rel_bins_stride == rel_bins
        const uint64_t tight = pack_m1
                                   ? (static_cast<uint64_t>(grp) * cfg.rel_bins * 4ULL)
                                   : (static_cast<uint64_t>(grp) * bq * cfg.rel_bins * 4ULL);
        return cfg.rel_tbl_core_stride_b >= std::min(need, tight);
    };

    // If caller supplied a smaller legacy rel_tbl_core_stride_b (e.g. 16 * rel_bins * 4) without plan_bq,
    // gracefully shrink G_grp / B_q so hoist still engages instead of falling back to slow non-hoist.
    if (cfg.offset_rel_tbl_scratch != UINT64_MAX && cfg.plan_bq == 0u && !use_gqa_pack_m1 &&
        !hoist_fits_scratch(B_q, G_grp, false)) {
        while (G_grp > 1u && !hoist_fits_scratch(B_q, G_grp, false)) G_grp--;
        while (B_q > kNpuNum && !hoist_fits_scratch(B_q, G_grp, false)) B_q = std::max(kNpuNum, B_q / 2u);
    }

    const bool has_block_plan =
        !cfg.block_plans.empty() &&
        (cfg.block_plans.size() ==
         static_cast<size_t>(n_streams) * div_up(n_tps, B_q) * num_kv_blocks);
    const bool has_bin_range =
        has_block_plan &&
        (cfg.qtile_bin_min.size() == static_cast<size_t>(n_streams) * div_up(n_tps, B_q)) &&
        (cfg.qtile_bin_max.size() == cfg.qtile_bin_min.size());

    // Hoist whenever scratch fits and either num_kv_blocks >= 2 or Contiguous2D block plans are provided.
    bool use_rel_tbl_hoist =
        (cfg.offset_rel_tbl_scratch != UINT64_MAX) &&
        (cfg.rel_bins <= 2048u) &&
        (num_kv_blocks >= 2u || has_block_plan) &&
        hoist_fits_scratch(B_q, G_grp, use_gqa_pack_m1);
    if (!use_rel_tbl_hoist && use_gqa_pack_m1 && cfg.offset_rel_tbl_scratch != UINT64_MAX &&
        cfg.rel_bins <= 2048u && cfg.rel_tbl_core_stride_b >= static_cast<uint64_t>(cfg.rel_bins) * 4ULL) {
        // Legacy small scratch with G_grp=1: keep hoist if requested by legacy test
        use_rel_tbl_hoist = false;
    }

    // Ensure LMEM fits (auto-shrink G_grp then B_q only when plan_bq wasn't locked by block_plans)
    while (calc_rel_bias_fa_lmem(B_q, G_grp, B_kv, D, R, cfg.rel_bins, use_rel_tbl_hoist, use_gqa_pack_m1) > kLaneSize) {
        if (!use_gqa_pack_m1 && G_grp > 1u) {
            G_grp--;
        } else if (!has_block_plan && !use_gqa_pack_m1 && B_q > kNpuNum) {
            B_q = std::max(kNpuNum, B_q / 2u);
        } else {
            break;
        }
    }

    const uint32_t row_c_cap = use_gqa_pack_m1 ? G_grp : B_q;
    const uint32_t n_q_slots = use_gqa_pack_m1 ? 1u : G_grp;
    const uint32_t kv_write_bq = std::min<uint32_t>(kNpuNum, M);

    // Allocate LMEM
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t q_bf_stride = align64(lmem_tensor_bytes(std::max(row_c_cap, kv_write_bq), D, TiuPrec::Bf16));
    const uint32_t q_bf_base = alloc(n_q_slots * q_bf_stride);
    const uint32_t k_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t v_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t r_bf_addr = alloc(lmem_tensor_bytes(row_c_cap, R, TiuPrec::Bf16));
    const uint32_t r_f32_addr = use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(row_c_cap, R, TiuPrec::Fp32));
    const uint32_t sink_bf_addr = alloc(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Bf16));
    const uint32_t sink_f32_stride = align64(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t sink_f32_base = alloc(n_q_slots * sink_f32_stride);
    const uint32_t rel_bias_tbl_bf_addr =
        use_rel_tbl_hoist ? alloc(lmem_tensor_bytes(cfg.rel_bins, R, TiuPrec::Bf16)) : 0u;
    const uint32_t rel_tbl_blk_f32_addr =
        use_rel_tbl_hoist ? alloc(lmem_tensor_bytes(row_c_cap, std::min(B_rb, cfg.rel_bins), TiuPrec::Fp32)) : 0u;
    const uint32_t rb_bf_addr[2] = {
        use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(row_c_cap, B_kv * R, TiuPrec::Bf16)),
        use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(row_c_cap, B_kv * R, TiuPrec::Bf16)),
    };
    const uint32_t rb_f32_addr = use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(row_c_cap, B_kv * R, TiuPrec::Fp32));
    const uint32_t rb_s_addr[2] = {
        alloc(lmem_tensor_bytes(row_c_cap, B_kv, TiuPrec::Fp32)),
        alloc(lmem_tensor_bytes(row_c_cap, B_kv, TiuPrec::Fp32)),
    };
    const uint32_t mask_f32_addr = alloc(lmem_tensor_bytes(use_gqa_pack_m1 ? kNpuNum : row_c_cap, B_kv, TiuPrec::Fp32));
    const uint32_t s_f32_addr = alloc(lmem_tensor_bytes(row_c_cap, B_kv, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc(lmem_tensor_bytes(row_c_cap, B_kv, TiuPrec::Fp32));
    const uint32_t s_bf_addr = alloc(lmem_tensor_bytes(row_c_cap, B_kv, TiuPrec::Bf16));
    const uint32_t o_acc_stride = align64(lmem_tensor_bytes(row_c_cap, D, TiuPrec::Fp32));
    const uint32_t o_acc_base = alloc(n_q_slots * o_acc_stride);
    const uint32_t pv_f32_addr = alloc(lmem_tensor_bytes(row_c_cap, D, TiuPrec::Fp32));
    const uint32_t gate_f32_addr = alloc(lmem_tensor_bytes(row_c_cap, D, TiuPrec::Fp32));
    const uint32_t exp_t0 = alloc(lmem_tensor_bytes(row_c_cap, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t exp_t1 = alloc(lmem_tensor_bytes(row_c_cap, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t exp_t2 = alloc(lmem_tensor_bytes(row_c_cap, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t exp_t3 = alloc(lmem_tensor_bytes(row_c_cap, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t col_state_stride = align64(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t m_prev_base = alloc(n_q_slots * col_state_stride);
    const uint32_t m_new_base = alloc(n_q_slots * col_state_stride);
    const uint32_t l_prev_base = alloc(n_q_slots * col_state_stride);
    const uint32_t m_blk_addr = alloc(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t l_blk_addr = alloc(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t alpha_addr = alloc(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t col_t0 = alloc(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t col_t1 = alloc(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t col_t2 = alloc(lmem_tensor_bytes(row_c_cap, 1u, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("RelBiasFa LMEM overflow: " + std::to_string(peak_lmem));
    }

    // Phase A: Write pre-clipped K and pre-normed V to persistent KV cache
    if (cfg.write_kv_cache) {
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t kh : core_kv_heads[c]) {
                const uint64_t head_kv_off = static_cast<uint64_t>(kh) * kv_head_stride_b;
                if (!cfg.kv_write_runs.empty()) {
                    for (const auto& run : cfg.kv_write_runs) {
                        uint32_t off = 0;
                        while (off < run.tok_len) {
                            const uint64_t abs_cell = run.cell_offset + off;
                            const uint64_t strm = (cfg.kv_stream_stride_b > 0ULL) ? (abs_cell / cfg.max_seq) : 0ULL;
                            const uint64_t loc = (cfg.kv_stream_stride_b > 0ULL) ? (abs_cell % cfg.max_seq) : abs_cell;
                            uint32_t tm = std::min(kv_write_bq, run.tok_len - off);
                            if (cfg.kv_stream_stride_b > 0ULL) {
                                tm = std::min<uint32_t>(tm, cfg.max_seq - static_cast<uint32_t>(loc));
                            }
                            const uint32_t m_abs = run.tok_start + off;
                            const uint64_t src_off = (static_cast<uint64_t>(m_abs) * kv_dim + kh * D) * 2ULL;
                            const uint64_t dst_off =
                                strm * cfg.kv_stream_stride_b + head_kv_off + loc * D * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_k + src_off, q_bf_base));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_base, cfg.tag_kv_k_write,
                                                           cfg.offset_kv_k + dst_off));
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_v + src_off, q_bf_base));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_base, cfg.tag_kv_v_write,
                                                           cfg.offset_kv_v + dst_off));
                            off += tm;
                        }
                    }
                } else {
                    const uint32_t n_w_groups = cfg.per_token_kv_write ? M : 1u;
                    const uint32_t group_toks = M / n_w_groups;
                    for (uint32_t s = 0; s < n_w_groups; ++s) {
                        const uint8_t kw_tag = cfg.per_token_kv_write ? cfg.kv_write_k_tags[s] : cfg.tag_kv_k_write;
                        const uint8_t vw_tag = cfg.per_token_kv_write ? cfg.kv_write_v_tags[s] : cfg.tag_kv_v_write;
                        const uint64_t sub256 = cfg.per_token_kv_write ? cfg.kv_write_sub256_offs[s] : cfg.kv_write_sub256_offs[0];
                        for (uint32_t off = 0; off < group_toks; off += kv_write_bq) {
                            const uint32_t tm = std::min(kv_write_bq, group_toks - off);
                            const uint32_t m_abs = s * group_toks + off;
                            const uint64_t src_off = (static_cast<uint64_t>(m_abs) * kv_dim + kh * D) * 2ULL;
                            const uint64_t dst_off = head_kv_off + sub256 + static_cast<uint64_t>(off) * D * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_k + src_off, q_bf_base));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_base, kw_tag, cfg.offset_kv_k + dst_off));
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_v + src_off, q_bf_base));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_base, vw_tag, cfg.offset_kv_v + dst_off));
                        }
                    }
                }
            }
        }
        if (!local_kv_ownership && num_cores > 1u) {
            cmd_buf.emit_all_cores_barrier(cfg.kv_ready_msg_id);
        }
    }

    // Phase B: GQA-Shared Double-Buffered Online FlashAttention + Indexed RelBias + Zero Sink + Gate
    const uint32_t rb_row_b = align_up(R, prec_eu_elems(TiuPrec::Bf16)) * 2u;
    const uint32_t num_q_tiles = div_up(n_tps, B_q);
    const uint32_t sk_stride = (cfg.sink_proj_stride > 0) ? cfg.sink_proj_stride : Hq;

    run_for_cores(num_cores, /*parallel=*/(M >= 32u), [&](uint32_t c) {
        auto& st = cmd_buf.core(c);
        if (use_rel_tbl_hoist && !core_q_heads[c].empty()) {
            st.emit_dma_tensor(make_s2l_2d(cfg.rel_bins, R, R, DmaFormat::Bf16,
                                           cfg.tag_aux, cfg.offset_rel_bias_bf16, rel_bias_tbl_bf_addr));
        }
        const uint64_t core_rel_tbl_off =
            use_rel_tbl_hoist ? (cfg.offset_rel_tbl_scratch + static_cast<uint64_t>(c) * cfg.rel_tbl_core_stride_b)
                              : 0ULL;

        // Build per-core Q-head groups that share a single KV head kh
        struct HeadGroup {
            uint32_t kh = 0;
            uint32_t qh0 = 0;
            uint32_t count = 0; // <= G_grp
        };
        std::vector<HeadGroup> groups;
        if (local_kv_ownership) {
            for (uint32_t kh : core_kv_heads[c]) {
                for (uint32_t g0 = 0; g0 < gqa_ratio; g0 += G_grp) {
                    const uint32_t cnt = std::min(G_grp, gqa_ratio - g0);
                    groups.push_back({kh, kh * gqa_ratio + g0, cnt});
                }
            }
        } else {
            for (uint32_t qh : core_q_heads[c]) {
                groups.push_back({qh / gqa_ratio, qh, 1u});
            }
        }

        // Helper: load S_rel bias [cur_rows, B_kv] FP32 for a given (plan, head_rel_tbl_off, bin_min, tbl_stride)
        auto load_hoisted_rb = [&](const RelBiasFaBlockPlan& bp, uint32_t cur_rows, uint32_t m_abs,
                                   uint32_t blk, uint64_t head_tbl_off, uint32_t bin_min,
                                   uint32_t tbl_stride, uint32_t dst_rb_s, bool m1_pack) {
            if (bp.rel_kind == RelBiasBlockKind::AllZeroBin) {
                return; // Handled directly via Sub(s, sink_f32) with zero DMA!
            }
            if (bp.rel_kind == RelBiasBlockKind::Contiguous2D && cfg.rel_bias_reversed) {
                const uint32_t col0 = static_cast<uint32_t>(bp.rev_start) - bin_min;
                const uint32_t cstride = (bp.rev_dq == 1u && !m1_pack) ? (tbl_stride - 1u) : tbl_stride;
                const uint64_t src_off = head_tbl_off + static_cast<uint64_t>(col0) * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(cur_rows, B_kv, cstride, DmaFormat::Fp32,
                                               cfg.tag_act, src_off, dst_rb_s));
            } else {
                const uint64_t idx_off = cfg.offset_bias_idxs +
                    (static_cast<uint64_t>(m_abs) * kv_bucket + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                DmaGatherDesc gd;
                gd.stride_enable = 1;
                gd.src_data_format = DmaFormat::Fp32;
                gd.src_csize = cur_rows;
                gd.src_hsize = tbl_stride;
                gd.src_wsize = 1;
                gd.src_cstride = tbl_stride;
                gd.src_hstride = 1;
                gd.dst_csize = cur_rows;
                gd.dst_hsize = B_kv;
                gd.dst_wsize = 1;
                gd.dst_cstride = B_kv;
                gd.dst_hstride = 1;
                gd.index_csize = m1_pack ? 1u : cur_rows;
                gd.index_hsize = B_kv;
                gd.index_cstride = kv_bucket;
                gd.src_addr = make_tagged_addr(cfg.tag_act, head_tbl_off);
                gd.dst_addr = make_lmem_dma_addr(dst_rb_s);
                gd.index_addr = make_tagged_addr(cfg.tag_dyn, idx_off);
                st.emit_dma_gather(gd);
            }
        };

        auto emit_fa_compute_one = [&](uint32_t cur_rows, uint32_t q_lmem, uint32_t sink_lmem,
                                       uint32_t o_lmem, uint32_t m_prev_lmem, uint32_t m_new_lmem,
                                       uint32_t l_prev_lmem, uint32_t k_lmem, uint32_t v_lmem,
                                       uint32_t rb_s_lmem, uint32_t rb_bf_lmem,
                                       const RelBiasFaBlockPlan& bp, uint32_t active_step) {
            st.emit_mm2(make_mm2(Mm2EuType::NT, cur_rows, B_kv, B_kv, D,
                                 q_lmem, k_lmem, s_f32_addr, TiuPrec::Fp32));
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, B_kv,
                          s_f32_addr, s_f32_addr, f32_bits(attn_scale));
            if (!bp.all_zero_mask) {
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_rows, B_kv,
                            s_f32_addr, s_f32_addr, mask_f32_addr);
            }

            if (bp.rel_kind == RelBiasBlockKind::AllZeroBin) {
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_rows, B_kv,
                                s_f32_addr, s_f32_addr, sink_lmem);
            } else if (use_rel_tbl_hoist) {
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_rows, B_kv,
                            s_f32_addr, s_f32_addr, rb_s_lmem);
            } else {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_rows, B_kv * R, rb_f32_addr, rb_bf_lmem);
                {
                    ArDesc mul;
                    mul.tsk_eu_typ = ArEuType::Mul;
                    mul.tsk_opd_num = 2;
                    mul.opt_res0_prec = TiuPrec::Fp32;
                    mul.opt_opd0_prec = TiuPrec::Fp32;
                    mul.opt_opd1_prec = TiuPrec::Fp32;
                    mul.short_res0_str = ShortStride::UserStride;
                    mul.short_opd0_str = ShortStride::UserStride;
                    mul.short_opd1_str = ShortStride::UserStride;
                    mul.res0_n = 1;
                    mul.res0_c = static_cast<uint16_t>(cur_rows);
                    mul.res0_h = static_cast<uint16_t>(B_kv);
                    mul.res0_w = static_cast<uint16_t>(R);
                    mul.res0_c_str = B_kv * R;
                    mul.res0_h_str = R;
                    mul.res0_w_str = 1;
                    mul.opd0_c_str = B_kv * R;
                    mul.opd0_h_str = R;
                    mul.opd0_w_str = 1;
                    mul.opd1_c_str = align_up(R, prec_eu_elems(TiuPrec::Fp32));
                    mul.opd1_h_str = 0;
                    mul.opd1_w_str = 1;
                    mul.res0_addr = rb_f32_addr;
                    mul.opd0_addr = rb_f32_addr;
                    mul.opd1_addr = r_f32_addr;
                    st.emit_ar(mul);
                }
                for (uint32_t r = 0; r < R; ++r) {
                    if (r == 0u) {
                        ArDesc cp;
                        cp.tsk_eu_typ = ArEuType::Copy;
                        cp.tsk_opd_num = 1;
                        cp.opt_res0_prec = TiuPrec::Fp32;
                        cp.opt_opd0_prec = TiuPrec::Fp32;
                        cp.short_res0_str = ShortStride::AlignEu;
                        cp.short_opd0_str = ShortStride::UserStride;
                        cp.res0_n = 1;
                        cp.res0_c = static_cast<uint16_t>(cur_rows);
                        cp.res0_h = 1;
                        cp.res0_w = static_cast<uint16_t>(B_kv);
                        cp.opd0_c_str = B_kv * R;
                        cp.opd0_h_str = 0;
                        cp.opd0_w_str = R;
                        cp.res0_addr = rb_s_addr[0];
                        cp.opd0_addr = rb_f32_addr;
                        st.emit_ar(cp);
                    } else {
                        ArDesc add;
                        add.tsk_eu_typ = ArEuType::Add;
                        add.tsk_opd_num = 2;
                        add.opt_res0_prec = TiuPrec::Fp32;
                        add.opt_opd0_prec = TiuPrec::Fp32;
                        add.opt_opd1_prec = TiuPrec::Fp32;
                        add.short_res0_str = ShortStride::AlignEu;
                        add.short_opd0_str = ShortStride::AlignEu;
                        add.short_opd1_str = ShortStride::UserStride;
                        add.res0_n = 1;
                        add.res0_c = static_cast<uint16_t>(cur_rows);
                        add.res0_h = 1;
                        add.res0_w = static_cast<uint16_t>(B_kv);
                        add.opd1_c_str = B_kv * R;
                        add.opd1_h_str = 0;
                        add.opd1_w_str = R;
                        add.res0_addr = rb_s_addr[0];
                        add.opd0_addr = rb_s_addr[0];
                        add.opd1_addr = rb_f32_addr + r * 4u;
                        st.emit_ar(add);
                    }
                }
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_rows, B_kv,
                                rb_s_addr[0], rb_s_addr[0], sink_lmem);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_rows, B_kv,
                            s_f32_addr, s_f32_addr, rb_s_addr[0]);
            }

            const uint32_t prev_max = (active_step & 1u) ? m_new_lmem : m_prev_lmem;
            const uint32_t next_max = (active_step & 1u) ? m_prev_lmem : m_new_lmem;
            const uint32_t block_max = (active_step > 0u) ? m_blk_addr : next_max;
            emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_rows, B_kv, block_max, s_f32_addr);

            if (active_step == 0u) {
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_rows, B_kv,
                                s_f32_addr, s_f32_addr, block_max);
                emit_lmem_fp32_exp(st, cur_rows, B_kv, s_f32_addr, p_f32_addr, exp_t0, exp_t1, exp_t2);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_rows, B_kv, l_prev_lmem, p_f32_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_rows, B_kv, s_bf_addr, p_f32_addr);
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_rows, D, B_kv, B_kv,
                                     s_bf_addr, v_lmem, o_lmem, TiuPrec::Fp32));
            } else {
                emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_rows, 1u, next_max, prev_max, m_blk_addr);
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_rows, 1u, alpha_addr, prev_max, next_max);
                emit_lmem_fp32_exp(st, cur_rows, 1u, alpha_addr, alpha_addr, col_t0, col_t1, col_t2);
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_rows, B_kv,
                                s_f32_addr, s_f32_addr, next_max);
                emit_lmem_fp32_exp(st, cur_rows, B_kv, s_f32_addr, p_f32_addr, exp_t0, exp_t1, exp_t2);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_rows, B_kv, l_blk_addr, p_f32_addr);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, 1u, l_prev_lmem, l_prev_lmem, alpha_addr);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_rows, 1u, l_prev_lmem, l_prev_lmem, l_blk_addr);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, D, o_lmem, o_lmem, alpha_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_rows, B_kv, s_bf_addr, p_f32_addr);
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_rows, D, B_kv, B_kv,
                                     s_bf_addr, v_lmem, pv_f32_addr, TiuPrec::Fp32));
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_rows, D, o_lmem, o_lmem, pv_f32_addr);
            }
        };

        auto emit_fa_finalize_one = [&](uint32_t cur_rows, uint32_t q_lmem, uint32_t o_lmem,
                                        uint32_t m_prev_lmem, uint32_t m_new_lmem, uint32_t l_prev_lmem,
                                        uint32_t n_active_blks, uint32_t row_stride,
                                        uint64_t q_in_off) {
            if (n_active_blks == 0u) {
                emit_ar_zero_f32(st, cur_rows, D, o_lmem);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_rows, D, q_lmem, o_lmem);
                st.emit_dma_tensor(make_l2s_2d(cur_rows, D, row_stride, DmaFormat::Bf16,
                                               q_lmem, cfg.tag_act, cfg.offset_out + q_in_off));
                return;
            }
            if (cfg.has_zero_sink) {
                const uint32_t final_max = (n_active_blks & 1u) ? m_new_lmem : m_prev_lmem;
                emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, cur_rows, 1u,
                              m_blk_addr, final_max, f32_bits(0.0f));
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_rows, 1u,
                            alpha_addr, final_max, m_blk_addr);
                emit_lmem_fp32_exp(st, cur_rows, 1u, alpha_addr, alpha_addr, col_t0, col_t1, col_t2);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, 1u,
                              l_blk_addr, m_blk_addr, f32_bits(-1.0f));
                emit_lmem_fp32_exp(st, cur_rows, 1u, l_blk_addr, l_blk_addr, col_t0, col_t1, col_t2);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, D,
                                o_lmem, o_lmem, alpha_addr);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, 1u,
                            l_prev_lmem, l_prev_lmem, alpha_addr);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_rows, 1u,
                            l_prev_lmem, l_prev_lmem, l_blk_addr);
            }
            emit_rcp_pos_fp32(st, cur_rows, 1u, alpha_addr, l_prev_lmem);
            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, D, o_lmem, o_lmem, alpha_addr);

            if (cfg.has_output_gate) {
                st.emit_dma_tensor(make_s2l_2d(cur_rows, D, row_stride, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_attn_gate + q_in_off, q_lmem));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_rows, D, gate_f32_addr, q_lmem);
                emit_lmem_fp32_sigmoid(st, cur_rows, D, gate_f32_addr, pv_f32_addr,
                                       exp_t0, exp_t1, exp_t2, exp_t3);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_rows, D, o_lmem, o_lmem, pv_f32_addr);
            }
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_rows, D, q_lmem, o_lmem);
            st.emit_dma_tensor(make_l2s_2d(cur_rows, D, row_stride, DmaFormat::Bf16,
                                           q_lmem, cfg.tag_act, cfg.offset_out + q_in_off));
        };

        auto precompute_rel_tbl = [&](uint32_t cur_rows, uint32_t sink_lmem,
                                      uint64_t dst_tbl_off, uint32_t bin_min, uint32_t bin_max,
                                      uint32_t tbl_stride) {
            const uint32_t n_bins = bin_max - bin_min;
            for (uint32_t rb_rel = 0; rb_rel < n_bins; rb_rel += B_rb) {
                const uint32_t tb = std::min(B_rb, n_bins - rb_rel);
                const uint32_t rb_abs = bin_min + rb_rel;
                // rb_abs is guaranteed 16-aligned by caller (bin_min % 16 == 0)
                const uint32_t tbl_sub = rel_bias_tbl_bf_addr + (rb_abs / kNpuNum) * rb_row_b;
                st.emit_mm2(make_mm2(Mm2EuType::NT, cur_rows, tb, tb, R,
                                     r_bf_addr, tbl_sub, rel_tbl_blk_f32_addr, TiuPrec::Fp32));
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_rows, tb,
                                rel_tbl_blk_f32_addr, rel_tbl_blk_f32_addr, sink_lmem);
                st.emit_dma_tensor(make_l2s_2d(cur_rows, tb, tbl_stride, DmaFormat::Fp32,
                                               rel_tbl_blk_f32_addr, cfg.tag_act,
                                               dst_tbl_off + static_cast<uint64_t>(rb_rel) * 4ULL));
            }
        };

        for (uint32_t s = 0; s < n_streams; ++s) {
            const uint8_t kr_tag = cfg.per_stream_kv_read ? cfg.kv_read_k_tags[s] : cfg.tag_kv_k_read;
            const uint8_t vr_tag = cfg.per_stream_kv_read ? cfg.kv_read_v_tags[s] : cfg.tag_kv_v_read;
            const uint32_t stream_tok_base = s * n_tps;
            const uint64_t stream_kv_base =
                cfg.kv_read_base_off + static_cast<uint64_t>(s) * cfg.kv_read_stream_stride_b;

            for (const auto& grp : groups) {
                const uint64_t head_kv_off = stream_kv_base + static_cast<uint64_t>(grp.kh) * kv_head_stride_b;

                for (uint32_t qt = 0; qt < num_q_tiles; ++qt) {
                    const uint32_t q_off = qt * B_q;
                    const uint32_t cur_bq = std::min(B_q, n_tps - q_off);
                    const uint32_t m_abs = stream_tok_base + q_off;
                    const size_t qt_flat = static_cast<size_t>(s) * num_q_tiles + qt;

                    // Collect active KV blocks for this (stream, q_tile)
                    std::vector<uint32_t> active_blks;
                    active_blks.reserve(num_kv_blocks);
                    bool any_need_rel_tbl = false;
                    bool any_general_gather = false;
                    for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
                        RelBiasFaBlockPlan bp{};
                        if (has_block_plan) {
                            bp = cfg.block_plans[qt_flat * num_kv_blocks + blk];
                        }
                        if (bp.all_masked && cfg.has_zero_sink) continue;
                        active_blks.push_back(blk);
                        if (bp.rel_kind != RelBiasBlockKind::AllZeroBin) any_need_rel_tbl = true;
                        if (bp.rel_kind == RelBiasBlockKind::GeneralGather) any_general_gather = true;
                    }
                    // If !has_zero_sink and every block was flagged masked, keep block 0 so softmax is well-defined
                    if (active_blks.empty() && !cfg.has_zero_sink) {
                        active_blks.push_back(0u);
                        any_need_rel_tbl = true;
                    }

                    uint32_t bin_min = 0u;
                    uint32_t bin_max = cfg.rel_bins;
                    if (use_rel_tbl_hoist && any_need_rel_tbl && has_bin_range && !any_general_gather) {
                        bin_min = (cfg.qtile_bin_min[qt_flat] / kNpuNum) * kNpuNum;
                        bin_max = std::min(cfg.rel_bins, std::max(bin_min + 1u, cfg.qtile_bin_max[qt_flat]));
                    }
                    const uint32_t raw_bins = std::max(1u, bin_max - bin_min);
                    uint32_t tbl_stride = raw_bins;
                    if (use_rel_tbl_hoist && any_need_rel_tbl) {
                        const uint32_t aligned_str = align_up(raw_bins, 64u);
                        const uint64_t need_aligned =
                            static_cast<uint64_t>(use_gqa_pack_m1 ? grp.count : (grp.count * cur_bq)) *
                            aligned_str * 4ULL;
                        if (need_aligned <= cfg.rel_tbl_core_stride_b) {
                            tbl_stride = aligned_str;
                        }
                    }

                    auto get_plan = [&](uint32_t blk) -> RelBiasFaBlockPlan {
                        if (has_block_plan) return cfg.block_plans[qt_flat * num_kv_blocks + blk];
                        return RelBiasFaBlockPlan{};
                    };

                    if (use_gqa_pack_m1) {
                        // ---- Fast GQA-Packed Decode / CB Path (n_tps == 1, cur_rows = G <= 16) ----
                        const uint32_t G = grp.count;
                        const uint64_t q_in_off = (static_cast<uint64_t>(m_abs) * q_dim + grp.qh0 * D) * 2ULL;
                        const uint64_t r_in_off = (static_cast<uint64_t>(m_abs) * r_dim + grp.qh0 * R) * 2ULL;
                        const uint64_t sk_in_off = (static_cast<uint64_t>(m_abs) * sk_stride + grp.qh0) * 2ULL;

                        if (active_blks.empty()) {
                            emit_fa_finalize_one(G, q_bf_base, o_acc_base, m_prev_base, m_new_base, l_prev_base,
                                                 0u, D, q_in_off);
                            continue;
                        }

                        st.emit_dma_tensor(make_s2l_2d(G, D, D, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_q + q_in_off, q_bf_base));
                        st.emit_dma_tensor(make_s2l_2d(G, 1u, 1u, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_sink_proj + sk_in_off, sink_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, G, 1u, sink_f32_base, sink_bf_addr);
                        if (any_need_rel_tbl) {
                            st.emit_dma_tensor(make_s2l_2d(G, R, R, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_r + r_in_off, r_bf_addr));
                            if (use_rel_tbl_hoist) {
                                precompute_rel_tbl(G, sink_f32_base, core_rel_tbl_off, bin_min, bin_max, tbl_stride);
                            } else {
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, G, R, r_f32_addr, r_bf_addr);
                            }
                        }

                        auto load_kv_rb_m1 = [&](uint32_t blk, uint32_t slot) {
                            const auto bp = get_plan(blk);
                            const uint64_t kv_blk_off = head_kv_off + static_cast<uint64_t>(blk) * B_kv * D * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                           kr_tag, cfg.offset_kv_k + kv_blk_off, k_blk_bf[slot]));
                            st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                           vr_tag, cfg.offset_kv_v + kv_blk_off, v_blk_bf[slot]));
                            if (bp.rel_kind != RelBiasBlockKind::AllZeroBin) {
                                if (use_rel_tbl_hoist) {
                                    load_hoisted_rb(bp, G, m_abs, blk, core_rel_tbl_off, bin_min, tbl_stride,
                                                    rb_s_addr[slot], /*m1_pack=*/true);
                                } else {
                                    const uint64_t idx_off = cfg.offset_bias_idxs +
                                        (static_cast<uint64_t>(m_abs) * kv_bucket + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                                    DmaGatherDesc gd;
                                    gd.stride_enable = 1;
                                    gd.src_data_format = DmaFormat::Bf16;
                                    gd.src_csize = 1;
                                    gd.src_hsize = cfg.rel_bins;
                                    gd.src_wsize = static_cast<uint16_t>(R);
                                    gd.src_cstride = cfg.rel_bins * R;
                                    gd.src_hstride = static_cast<uint16_t>(R);
                                    gd.dst_csize = G;
                                    gd.dst_hsize = B_kv;
                                    gd.dst_wsize = static_cast<uint16_t>(R);
                                    gd.dst_cstride = B_kv * R;
                                    gd.dst_hstride = static_cast<uint16_t>(R);
                                    gd.index_csize = 1;
                                    gd.index_hsize = B_kv;
                                    gd.index_cstride = kv_bucket;
                                    gd.src_addr = make_tagged_addr(cfg.tag_aux, cfg.offset_rel_bias_bf16);
                                    gd.dst_addr = make_lmem_dma_addr(rb_bf_addr[slot]);
                                    gd.index_addr = make_tagged_addr(cfg.tag_dyn, idx_off);
                                    st.emit_dma_gather(gd);
                                }
                            }
                        };

                        load_kv_rb_m1(active_blks[0], 0u);
                        for (size_t bi = 0; bi < active_blks.size(); ++bi) {
                            const uint32_t blk = active_blks[bi];
                            const uint32_t slot = static_cast<uint32_t>(bi & 1u);
                            const auto bp = get_plan(blk);
                            if (!bp.all_zero_mask) {
                                const uint64_t mask_off =
                                    (static_cast<uint64_t>(m_abs) * kv_bucket + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                                st.emit_dma_tensor(make_s2l_2d(1u, B_kv, kv_bucket, DmaFormat::Fp32,
                                                               cfg.tag_dyn, cfg.offset_attn_mask + mask_off,
                                                               mask_f32_addr));
                                emit_lane_bcast(st, TiuPrec::Fp32, B_kv, mask_f32_addr, mask_f32_addr);
                            }

                            st.parallel_begin();
                            if (bi + 1u < active_blks.size()) {
                                load_kv_rb_m1(active_blks[bi + 1u], slot ^ 1u);
                            }
                            emit_fa_compute_one(G, q_bf_base, sink_f32_base, o_acc_base,
                                                m_prev_base, m_new_base, l_prev_base,
                                                k_blk_bf[slot], v_blk_bf[slot],
                                                rb_s_addr[slot], rb_bf_addr[slot],
                                                bp, static_cast<uint32_t>(bi));
                            st.parallel_end();
                        }

                        emit_fa_finalize_one(G, q_bf_base, o_acc_base, m_prev_base, m_new_base, l_prev_base,
                                             static_cast<uint32_t>(active_blks.size()), D, q_in_off);
                        continue;
                    }

                    // ---- Wide B_q GQA-Shared Prefill Path (shares K/V & mask across grp.count Q-heads!) ----
                    const uint64_t head_rel_tbl_stride_b = static_cast<uint64_t>(cur_bq) * tbl_stride * 4ULL;

                    if (active_blks.empty()) {
                        for (uint32_t g = 0; g < grp.count; ++g) {
                            const uint32_t qh = grp.qh0 + g;
                            const uint64_t q_in_off = (static_cast<uint64_t>(m_abs) * q_dim + qh * D) * 2ULL;
                            emit_fa_finalize_one(cur_bq, q_bf_base + g * q_bf_stride, o_acc_base + g * o_acc_stride,
                                                 m_prev_base + g * col_state_stride, m_new_base + g * col_state_stride,
                                                 l_prev_base + g * col_state_stride, 0u, q_dim, q_in_off);
                        }
                        continue;
                    }

                    // Preload Q, sink, and precompute S_rel (if hoisted) for all grp.count heads in this KV group
                    for (uint32_t g = 0; g < grp.count; ++g) {
                        const uint32_t qh = grp.qh0 + g;
                        const uint64_t q_in_off = (static_cast<uint64_t>(m_abs) * q_dim + qh * D) * 2ULL;
                        const uint64_t r_in_off = (static_cast<uint64_t>(m_abs) * r_dim + qh * R) * 2ULL;
                        const uint64_t sk_in_off = (static_cast<uint64_t>(m_abs) * sk_stride + qh) * 2ULL;
                        const uint32_t q_lmem = q_bf_base + g * q_bf_stride;
                        const uint32_t sk_lmem = sink_f32_base + g * sink_f32_stride;

                        st.emit_dma_tensor(make_s2l_2d(cur_bq, D, q_dim, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_q + q_in_off, q_lmem));
                        st.emit_dma_tensor(make_s2l_2d(cur_bq, 1u, sk_stride, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_sink_proj + sk_in_off, sink_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, 1u, sk_lmem, sink_bf_addr);
                        if (any_need_rel_tbl && use_rel_tbl_hoist) {
                            st.emit_dma_tensor(make_s2l_2d(cur_bq, R, r_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_r + r_in_off, r_bf_addr));
                            precompute_rel_tbl(cur_bq, sk_lmem, core_rel_tbl_off + g * head_rel_tbl_stride_b,
                                               bin_min, bin_max, tbl_stride);
                        } else if (!use_rel_tbl_hoist && grp.count == 1u) {
                            st.emit_dma_tensor(make_s2l_2d(cur_bq, R, r_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_r + r_in_off, r_bf_addr));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, R, r_f32_addr, r_bf_addr);
                        }
                    }

                    auto load_kv_only = [&](uint32_t blk, uint32_t slot) {
                        const uint64_t kv_blk_off = head_kv_off + static_cast<uint64_t>(blk) * B_kv * D * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                       kr_tag, cfg.offset_kv_k + kv_blk_off, k_blk_bf[slot]));
                        st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                       vr_tag, cfg.offset_kv_v + kv_blk_off, v_blk_bf[slot]));
                    };
                    auto load_nonhoist_rb = [&](uint32_t blk, uint32_t slot) {
                        const uint64_t idx_off = cfg.offset_bias_idxs +
                            (static_cast<uint64_t>(m_abs) * kv_bucket + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                        DmaGatherDesc gd;
                        gd.stride_enable = 1;
                        gd.src_data_format = DmaFormat::Bf16;
                        gd.src_csize = 1;
                        gd.src_hsize = cfg.rel_bins;
                        gd.src_wsize = static_cast<uint16_t>(R);
                        gd.src_cstride = cfg.rel_bins * R;
                        gd.src_hstride = static_cast<uint16_t>(R);
                        gd.dst_csize = cur_bq;
                        gd.dst_hsize = B_kv;
                        gd.dst_wsize = static_cast<uint16_t>(R);
                        gd.dst_cstride = B_kv * R;
                        gd.dst_hstride = static_cast<uint16_t>(R);
                        gd.index_csize = cur_bq;
                        gd.index_hsize = B_kv;
                        gd.index_cstride = kv_bucket;
                        gd.src_addr = make_tagged_addr(cfg.tag_aux, cfg.offset_rel_bias_bf16);
                        gd.dst_addr = make_lmem_dma_addr(rb_bf_addr[slot]);
                        gd.index_addr = make_tagged_addr(cfg.tag_dyn, idx_off);
                        st.emit_dma_gather(gd);
                    };

                    // Prime block 0 KV (+ non-hoist rb if needed)
                    load_kv_only(active_blks[0], 0u);
                    if (!use_rel_tbl_hoist && get_plan(active_blks[0]).rel_kind != RelBiasBlockKind::AllZeroBin) {
                        load_nonhoist_rb(active_blks[0], 0u);
                    }

                    for (size_t bi = 0; bi < active_blks.size(); ++bi) {
                        const uint32_t blk = active_blks[bi];
                        const uint32_t slot = static_cast<uint32_t>(bi & 1u);
                        const auto bp = get_plan(blk);
                        const bool need_rb_dma = use_rel_tbl_hoist && (bp.rel_kind != RelBiasBlockKind::AllZeroBin);

                        if (!bp.all_zero_mask) {
                            const uint64_t mask_off =
                                (static_cast<uint64_t>(m_abs) * kv_bucket + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                            st.emit_dma_tensor(make_s2l_2d(cur_bq, B_kv, kv_bucket, DmaFormat::Fp32,
                                                           cfg.tag_dyn, cfg.offset_attn_mask + mask_off,
                                                           mask_f32_addr));
                        }

                        if (need_rb_dma) {
                            load_hoisted_rb(bp, cur_bq, m_abs, blk, core_rel_tbl_off, bin_min, tbl_stride,
                                            rb_s_addr[0], /*m1_pack=*/false);
                        }

                        for (uint32_t g = 0; g < grp.count; ++g) {
                            const uint32_t rb_slot = g & 1u;
                            const bool is_last_g = (g + 1u == grp.count);
                            if (!use_rel_tbl_hoist && grp.count > 1u && bp.rel_kind != RelBiasBlockKind::AllZeroBin) {
                                const uint32_t qh = grp.qh0 + g;
                                const uint64_t r_in_off = (static_cast<uint64_t>(m_abs) * r_dim + qh * R) * 2ULL;
                                st.emit_dma_tensor(make_s2l_2d(cur_bq, R, r_dim, DmaFormat::Bf16,
                                                               cfg.tag_act, cfg.offset_r + r_in_off, r_bf_addr));
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, R, r_f32_addr, r_bf_addr);
                            }

                            st.parallel_begin();
                            if (!is_last_g && need_rb_dma) {
                                load_hoisted_rb(bp, cur_bq, m_abs, blk,
                                                core_rel_tbl_off + (g + 1u) * head_rel_tbl_stride_b,
                                                bin_min, tbl_stride, rb_s_addr[rb_slot ^ 1u], /*m1_pack=*/false);
                            } else if (is_last_g && bi + 1u < active_blks.size()) {
                                load_kv_only(active_blks[bi + 1u], slot ^ 1u);
                                if (!use_rel_tbl_hoist &&
                                    get_plan(active_blks[bi + 1u]).rel_kind != RelBiasBlockKind::AllZeroBin) {
                                    load_nonhoist_rb(active_blks[bi + 1u], slot ^ 1u);
                                }
                            }
                            emit_fa_compute_one(cur_bq,
                                                q_bf_base + g * q_bf_stride,
                                                sink_f32_base + g * sink_f32_stride,
                                                o_acc_base + g * o_acc_stride,
                                                m_prev_base + g * col_state_stride,
                                                m_new_base + g * col_state_stride,
                                                l_prev_base + g * col_state_stride,
                                                k_blk_bf[slot], v_blk_bf[slot],
                                                rb_s_addr[rb_slot], rb_bf_addr[slot],
                                                bp, static_cast<uint32_t>(bi));
                            st.parallel_end();
                        }
                    }

                    for (uint32_t g = 0; g < grp.count; ++g) {
                        const uint32_t qh = grp.qh0 + g;
                        const uint64_t q_in_off = (static_cast<uint64_t>(m_abs) * q_dim + qh * D) * 2ULL;
                        emit_fa_finalize_one(cur_bq,
                                             q_bf_base + g * q_bf_stride,
                                             o_acc_base + g * o_acc_stride,
                                             m_prev_base + g * col_state_stride,
                                             m_new_base + g * col_state_stride,
                                             l_prev_base + g * col_state_stride,
                                             static_cast<uint32_t>(active_blks.size()),
                                             q_dim, q_in_off);
                    }
                }
            }
        }
    });

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 6. Sparse MoE FFN with SiTU Activation (1-Launch Decode + Bucketed Prefill)
// ============================================================================

namespace {

// Verified-silicon fast lossless weight dequant helper for Loop MoE:
// Uses ArithShift + Or(1) + Mul for NVFP4 E2M1 sign decode (replaces 2 bin + 2 imm with 1 bin + 3 imm),
// delegating all non-NVFP4 weight formats directly to emit_dequant_weight_tile_lmem.
void emit_dequant_weight_tile_loop(CoreCmdStream& st, uint32_t tn, uint32_t tk,
                                   uint32_t group_size, uint32_t weight_bits, bool weight_signed,
                                   uint32_t w_lo_lmem, uint32_t w_hi_lmem,
                                   uint32_t u8_q_lmem, uint32_t q_lmem, uint32_t dq_lmem,
                                   uint16_t sym_zp_bf16) {
    if (!is_nvfp4_weight(weight_bits, sym_zp_bf16, group_size)) {
        emit_dequant_weight_tile_lmem(st, tn, tk, group_size, weight_bits, weight_signed,
                                      w_lo_lmem, w_hi_lmem, u8_q_lmem, q_lmem, dq_lmem, sym_zp_bf16);
        return;
    }
    assert(group_size == 16u && (tk % 32u) == 0);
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
        if (op == ArEuType::LogicShift) a.opd2_n_str = 3u;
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

    const uint32_t s0_cstr = u8_eu_stride(tk / 2u);
    emit_u8_const_strided(ArEuType::And, tk / 16u, 8u,
                          u8_q_lmem, tk, 16u, w_lo_lmem, s0_cstr, 8u, 0x0fu, false);
    emit_u8_const_strided(ArEuType::LogicShift, tk / 16u, 8u,
                          u8_q_lmem + 8u, tk, 16u, w_lo_lmem, s0_cstr, 8u, static_cast<uint8_t>(-4), true);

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
        if (op == ArEuType::LogicShift || op == ArEuType::ArithShift) a.opd2_n_str = 3u;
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

    // Magnitude m = u & 7 -> {0,1,2,3,4,6,8,12} in 6 ops (saves 1 full INT8 Sub pass):
    //   t1 = m + max(m, 4)          -> {4,5,6,7,8,10,12,14}
    //   t1 = t1 + max(t1, 12) - 16  -> {0,1,2,3,4,6,8,12}
    emit_i8_imm(ArEuType::And, t1, u8_q_lmem, 7u);
    emit_i8_imm(ArEuType::Max, t2, t1, 4u);
    emit_i8_bin(ArEuType::Add, t1, t1, t2);
    emit_i8_imm(ArEuType::Max, t2, t1, 12u);
    emit_i8_bin(ArEuType::Add, t1, t1, t2);
    emit_i8_imm(ArEuType::Sub, t1, t1, 16u);
    // Sign multiplier: (arith_rshift(u << 4, 7) | 1) in {+1, -1}; signed INT8 mul -> {-12..+12}
    emit_i8_imm(ArEuType::LogicShift, t2, u8_q_lmem, 4u, false, false);
    emit_i8_imm(ArEuType::ArithShift, t2, t2, static_cast<uint8_t>(-7), true, true);
    emit_i8_imm(ArEuType::Or, t2, t2, 1u, false, false);
    emit_i8_bin(ArEuType::Mul, u8_q_lmem, t1, t2, true);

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
        m.opd1_c_str = ng;
        m.opd1_h_str = 1u;
        m.opd1_w_str = 0u;
        m.res0_addr = dq_lmem;
        m.opd0_addr = dq_lmem;
        m.opd1_addr = q_lmem;
        st.emit_ar(m);
    }
}

} // namespace

namespace {

// Check whether a row-major sliced MoE tensor can be gathered in 16-lane contiguous
// block-major bursts (lane l holds rows [ln_in + l*r .. ln_in + (l+1)*r - 1]):
// turns 288B/1152B scattered gathers into 2.6KB/10.4KB bursts (gather_eff_2048b = 0.898)
// with zero weight repacking!
bool can_use_block_major_gather(const MoeSlicedWeightLayout& sl, uint32_t tn,
                                uint32_t p0, uint32_t p1, uint32_t ng, uint16_t sym_zp) {
    if (sl.lane_major || (tn % kNpuNum) != 0 || tn < 2u * kNpuNum) return false;
    const uint32_t r = tn / kNpuNum;
    if ((p0 % kEuBytes) != 0 || (sl.w0_exp_stride % 4ULL) != 0 || (sl.w0_exp_stride / 4ULL) > UINT16_MAX) {
        return false;
    }
    if ((r * p0) / 4u > UINT16_MAX) return false;
    if (p1 > 0u) {
        if ((p1 % kEuBytes) != 0 || (sl.w1_exp_stride % 4ULL) != 0 || (sl.w1_exp_stride / 4ULL) > UINT16_MAX) {
            return false;
        }
        if ((r * p1) / 4u > UINT16_MAX) return false;
    }
    const uint32_t q_elem_b = (sym_zp != 0u) ? 2u : 4u;
    const uint32_t q_row_b = ng * q_elem_b;
    if ((q_row_b % kEuBytes) != 0 || (sl.q_exp_stride % q_elem_b) != 0 ||
        (sl.q_exp_stride / q_elem_b) > UINT16_MAX || (r * ng) > UINT16_MAX) {
        return false;
    }
    return true;
}

DmaGatherDesc make_s2l_gather_block_major_weight(uint32_t tn, uint32_t row_bytes,
                                                 uint64_t exp_stride, uint32_t n_experts,
                                                 uint8_t tag_w, uint64_t slice_base_off,
                                                 uint32_t ln_in_slice,
                                                 uint32_t idx_lmem_addr, uint32_t dst_lmem) {
    const uint32_t r = tn / kNpuNum;
    const uint32_t w_u32 = (r * row_bytes) / 4u;
    DmaGatherDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Int32;
    d.src_csize = kNpuNum;
    d.src_hsize = n_experts;
    d.src_wsize = static_cast<uint16_t>(w_u32);
    d.src_cstride = w_u32;
    d.src_hstride = static_cast<uint16_t>(exp_stride / 4ULL);
    d.dst_csize = kNpuNum;
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w_u32);
    d.dst_cstride = w_u32;
    d.dst_hstride = static_cast<uint16_t>(w_u32);
    d.index_csize = 1;
    d.index_hsize = 1;
    d.index_cstride = 1;
    d.src_addr = make_tagged_addr(tag_w, slice_base_off + static_cast<uint64_t>(ln_in_slice) * row_bytes);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    d.index_addr = make_lmem_dma_addr(idx_lmem_addr);
    return d;
}

DmaGatherDesc make_s2l_gather_block_major_scale(uint32_t tn, uint32_t ng,
                                                uint64_t exp_stride, uint32_t n_experts,
                                                uint16_t sym_zp,
                                                uint8_t tag_q, uint64_t slice_base_off,
                                                uint32_t ln_in_slice,
                                                uint32_t idx_lmem_addr, uint32_t dst_lmem) {
    const bool sym2b = (sym_zp != 0u);
    const uint32_t elem_b = sym2b ? 2u : 4u;
    const uint32_t r = tn / kNpuNum;
    const uint32_t w_elems = r * ng;
    DmaGatherDesc d;
    d.stride_enable = 1;
    d.src_data_format = sym2b ? DmaFormat::Int16 : DmaFormat::Int32;
    d.src_csize = kNpuNum;
    d.src_hsize = n_experts;
    d.src_wsize = static_cast<uint16_t>(w_elems);
    d.src_cstride = w_elems;
    d.src_hstride = static_cast<uint16_t>(exp_stride / elem_b);
    d.dst_csize = kNpuNum;
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w_elems);
    d.dst_cstride = w_elems;
    d.dst_hstride = static_cast<uint16_t>(w_elems);
    d.index_csize = 1;
    d.index_hsize = 1;
    d.index_cstride = 1;
    d.src_addr = make_tagged_addr(tag_q, slice_base_off + static_cast<uint64_t>(ln_in_slice) * ng * elem_b);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    d.index_addr = make_lmem_dma_addr(idx_lmem_addr);
    return d;
}

// Store [tn, 1] BF16 from LMEM to DDR [tn] BF16 when LMEM is in block_major order
// (lane l, chunk r in [0..r_per_lane-1] holds logical row l * r_per_lane + r).
DmaTensorDesc make_l2s_block_major_vec_bf16(uint32_t tn, uint32_t src_lmem,
                                            uint8_t dst_tag, uint64_t dst_off) {
    const uint32_t r = tn / kNpuNum;
    DmaTensorDesc sd;
    sd.stride_enable = 1;
    sd.src_data_format = DmaFormat::Bf16;
    sd.src_nsize = 1;
    sd.src_csize = kNpuNum;
    sd.src_hsize = static_cast<uint16_t>(r);
    sd.src_wsize = 1;
    sd.src_nstride = r * 16u;
    sd.src_cstride = r * 16u;
    sd.src_hstride = 16u;
    sd.src_wstride = 1;
    sd.dst_nsize = 1;
    sd.dst_csize = kNpuNum;
    sd.dst_hsize = static_cast<uint16_t>(r);
    sd.dst_wsize = 1;
    sd.dst_nstride = tn;
    sd.dst_cstride = r;
    sd.dst_hstride = 1;
    sd.dst_wstride = 1;
    sd.src_addr = make_lmem_dma_addr(src_lmem);
    sd.dst_addr = make_tagged_addr(dst_tag, dst_off);
    return sd;
}

} // namespace

uint32_t emit_situ_moe_decode_4core(MultiCoreCmdBuffer& cmd_buf,
                                    const SituMoeDecodeConfig& cfg,
                                    uint16_t& msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t N_exp = cfg.ffn_exp_size;
    const uint32_t K_slots = cfg.top_k;
    if (H == 0 || (H % 64u) != 0 || N_exp == 0 || (N_exp % 64u) != 0 ||
        K_slots == 0 || !cfg.gate_up_sliced.enabled() || !cfg.down_sliced.enabled()) {
        throw std::invalid_argument("SituMoeDecodeConfig: invalid dimensions or unsliced weights");
    }
    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    uint32_t peak_lmem = 0;

    // ---- Phase 1: Merged gate_up_exps GDMA_gather + per-expert gate_up_scale + SiTU ----
    {
        const auto& sl = cfg.gate_up_sliced;
        if ((N_exp % sl.slice_n) != 0) {
            throw std::invalid_argument("SituMoeDecodeConfig: ffn_exp_size must be multiple of gate_up slice_n");
        }
        const uint32_t gs = cfg.gate_up_group_size;
        const uint32_t ng_h = H / gs;
        const uint32_t p0 = plane0_k_bytes(H, cfg.gate_up_bits);
        const uint32_t p1 = plane1_k_bytes(H, cfg.gate_up_bits);

        uint32_t exp_n_start[kCoreNum] = {0}, exp_n_len[kCoreNum] = {0};
        partition_n_cores(N_exp, num_cores, exp_n_start, exp_n_len);
        const uint32_t max_core_n = *std::max_element(exp_n_len, exp_n_len + num_cores);

        const uint32_t x_sz = lmem_tensor_bytes(1u, H, TiuPrec::Bf16);
        const uint32_t idx_sz = lmem_tensor_bytes(1u, K_slots * 8u, TiuPrec::Int32);
        const uint32_t sc_one_sz = align64(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        const uint32_t sc_all_sz = cfg.has_gate_up_scale ? (K_slots * sc_one_sz) : 0u;
        const uint32_t sc_s0_sz = cfg.has_gate_up_scale ? lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32) : 0u;

        auto calc_p1 = [&](uint32_t tn, bool db) {
            const uint32_t w_sz = div_up(tn, kNpuNum) * u8_eu_stride(p0);
            const uint32_t whi_sz = p1 ? (div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u;
            const uint32_t q_sz = div_up(tn, kNpuNum) * align_up(ng_h * 4u, kEuBytes);
            const uint32_t u8q_sz = lmem_tensor_bytes(tn, H, TiuPrec::Int8);
            const uint32_t dq_sz = lmem_tensor_bytes(tn, H, TiuPrec::Bf16);
            const uint32_t v_f = lmem_tensor_bytes(tn, 1u, TiuPrec::Fp32);
            const uint32_t v_bf = lmem_tensor_bytes(tn, 1u, TiuPrec::Bf16);
            const uint32_t wq_set = align64(w_sz) + (p1 ? align64(whi_sz) : 0u) + align64(q_sz);
            return align64(x_sz) + align64(idx_sz) + align64(sc_all_sz) + align64(sc_s0_sz) +
                   (db ? 2u : 1u) * wq_set +
                   align64(u8q_sz) + align64(dq_sz) + 8u * align64(v_f) +
                   (db ? 2u : 1u) * align64(v_bf);
        };
        uint32_t tn_cap = std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_n));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        while (tn_cap > kNpuNum && calc_p1(tn_cap, false) > kLaneSize) {
            tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
        }
        const bool use_db = (calc_p1(tn_cap, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_lmem = alloc(x_sz);
        const uint32_t idx_lmem = alloc(idx_sz);
        const uint32_t sc_s0_lmem = cfg.has_gate_up_scale ? alloc(sc_s0_sz) : 0u;
        const uint32_t sc_bc_base = cfg.has_gate_up_scale ? alloc(sc_all_sz) : 0u;
        uint32_t w_addr[2] = {0, 0}, whi_addr[2] = {0, 0}, q_addr[2] = {0, 0};
        for (uint32_t b = 0; b < (use_db ? 2u : 1u); ++b) {
            w_addr[b] = alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p0));
            whi_addr[b] = p1 ? alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p1)) : 0u;
            q_addr[b] = alloc(div_up(tn_cap, kNpuNum) * align_up(ng_h * 4u, kEuBytes));
        }
        if (!use_db) {
            w_addr[1] = w_addr[0];
            whi_addr[1] = whi_addr[0];
            q_addr[1] = q_addr[0];
        }
        const uint32_t u8q_addr = alloc(lmem_tensor_bytes(tn_cap, H, TiuPrec::Int8));
        const uint32_t dq_addr = alloc(lmem_tensor_bytes(tn_cap, H, TiuPrec::Bf16));
        const uint32_t gate_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t up_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t out_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t0 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t1 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t2 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t3 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t4 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t out_bf[2] = {
            alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16)),
            use_db ? alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t out_bf1 = use_db ? out_bf[1] : out_bf[0];
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("SituMoe Phase 1 LMEM overflow");
        }

        const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
        struct P1Job { uint32_t s, n_abs, tn; };
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (exp_n_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_norm_x, x_lmem));
            st.emit_dma_tensor(make_s2l_2d(1u, K_slots * 8u, K_slots * 8u, DmaFormat::Int32,
                                           cfg.tag_act, cfg.offset_top_idx_eu, idx_lmem));

            if (cfg.has_gate_up_scale) {
                for (uint32_t s = 0; s < K_slots; ++s) {
                    const uint32_t cur_idx = idx_lmem + s * kEuBytes;
                    DmaGatherDesc gs_d;
                    gs_d.stride_enable = 1;
                    gs_d.src_data_format = DmaFormat::Fp32;
                    gs_d.src_csize = 1;
                    gs_d.src_hsize = cfg.n_experts;
                    gs_d.src_wsize = 1;
                    gs_d.src_cstride = cfg.n_experts;
                    gs_d.src_hstride = 1;
                    gs_d.dst_csize = 1;
                    gs_d.dst_hsize = 1;
                    gs_d.dst_wsize = 1;
                    gs_d.dst_cstride = 1;
                    gs_d.dst_hstride = 1;
                    gs_d.index_csize = 1;
                    gs_d.index_hsize = 1;
                    gs_d.index_cstride = 1;
                    gs_d.src_addr = make_tagged_addr(cfg.tag_aux, cfg.offset_gate_up_scale);
                    gs_d.dst_addr = make_lmem_dma_addr(sc_s0_lmem);
                    gs_d.index_addr = make_lmem_dma_addr(cur_idx);
                    st.emit_dma_gather(gs_d);
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, sc_bc_base + s * sc_one_sz, sc_s0_lmem);
                }
            }

            std::vector<P1Job> jobs;
            jobs.reserve(K_slots * 4u);
            for (uint32_t s = 0; s < K_slots; ++s) {
                uint32_t ln = 0;
                while (ln < exp_n_len[c]) {
                    const uint32_t n_abs = exp_n_start[c] + ln;
                    const uint32_t ln_in = n_abs % sl.slice_n;
                    const uint32_t tn = std::min({tn_cap, exp_n_len[c] - ln, sl.slice_n - ln_in});
                    jobs.push_back({s, n_abs, tn});
                    ln += tn;
                }
            }

            auto load_half = [&](const P1Job& jb, bool is_up, uint32_t buf) {
                const uint32_t row_abs = is_up ? (N_exp + jb.n_abs) : jb.n_abs;
                const uint32_t s_id = row_abs / sl.slice_n;
                const uint32_t ln_in = row_abs % sl.slice_n;
                const uint32_t cur_idx = idx_lmem + jb.s * kEuBytes;
                const bool use_bm = can_use_block_major_gather(sl, jb.tn, p0, p1, ng_h, cfg.gate_up_sym_zp);
                if (use_bm) {
                    st.emit_dma_gather(make_s2l_gather_block_major_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_gate_up_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr[buf]));
                    if (p1) {
                        st.emit_dma_gather(make_s2l_gather_block_major_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_gate_up_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr[buf]));
                    }
                    st.emit_dma_gather(make_s2l_gather_block_major_scale(
                        jb.tn, ng_h, sl.q_exp_stride, sl.n_experts, cfg.gate_up_sym_zp,
                        cfg.tag_gate_up_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr[buf]));
                } else {
                    st.emit_dma_gather(make_s2l_gather_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_gate_up_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr[buf], lm_sn));
                    if (p1) {
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_gate_up_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr[buf], lm_sn));
                    }
                    st.emit_dma_gather(make_s2l_gather_scale(
                        jb.tn, ng_h, sl.q_exp_stride, sl.n_experts, cfg.gate_up_sym_zp,
                        cfg.tag_gate_up_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr[buf], lm_sn));
                }
            };

            auto store_out = [&](const P1Job& jb, uint32_t src_bf) {
                const uint64_t dst_off =
                    cfg.offset_moe_act + (static_cast<uint64_t>(jb.s) * N_exp + jb.n_abs) * 2ULL;
                if (can_use_block_major_gather(sl, jb.tn, p0, p1, ng_h, cfg.gate_up_sym_zp)) {
                    st.emit_dma_tensor(make_l2s_block_major_vec_bf16(jb.tn, src_bf, cfg.tag_act, dst_off));
                    return;
                }
                DmaTensorDesc sd;
                sd.stride_enable = 1;
                sd.src_data_format = DmaFormat::Bf16;
                sd.src_nsize = 1;
                sd.src_csize = static_cast<uint16_t>(jb.tn);
                sd.src_hsize = 1;
                sd.src_wsize = 1;
                sd.src_nstride = div_up(jb.tn, kNpuNum) * 16u;
                sd.src_cstride = 16u;
                sd.src_hstride = 16u;
                sd.src_wstride = 1;
                sd.dst_nsize = 1;
                sd.dst_csize = static_cast<uint16_t>(jb.tn);
                sd.dst_hsize = 1;
                sd.dst_wsize = 1;
                sd.dst_nstride = jb.tn;
                sd.dst_cstride = 1;
                sd.dst_hstride = 1;
                sd.dst_wstride = 1;
                sd.src_addr = make_lmem_dma_addr(src_bf);
                sd.dst_addr = make_tagged_addr(cfg.tag_act, dst_off);
                st.emit_dma_tensor(sd);
            };

            if (use_db && !jobs.empty()) {
                load_half(jobs[0], /*is_up=*/false, 0u);
                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    const uint32_t cur_out = (ji & 1u) ? out_bf1 : out_bf[0];
                    const uint32_t prev_out = (ji & 1u) ? out_bf[0] : out_bf1;
                    st.parallel_begin();
                    if (ji > 0u) {
                        store_out(jobs[ji - 1u], prev_out);
                    }
                    load_half(jb, /*is_up=*/true, 1u);
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, H, dq_addr, x_lmem, gate_f, TiuPrec::Fp32));
                    st.parallel_end();

                    st.parallel_begin();
                    if (ji + 1u < jobs.size()) {
                        load_half(jobs[ji + 1u], /*is_up=*/false, 0u);
                    }
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, H, dq_addr, x_lmem, up_f, TiuPrec::Fp32));
                    if (cfg.has_gate_up_scale) {
                        const uint32_t sc_bc = sc_bc_base + jb.s * sc_one_sz;
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, gate_f, gate_f, sc_bc);
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, up_f, up_f, sc_bc);
                    }
                    emit_lmem_fp32_situ(st, jb.tn, 1u, gate_f, up_f, out_f,
                                        cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, cur_out, out_f);
                    st.parallel_end();
                }
                store_out(jobs.back(), ((jobs.size() - 1u) & 1u) ? out_bf1 : out_bf[0]);
            } else {
                for (const auto& jb : jobs) {
                    load_half(jb, /*is_up=*/false, 0u);
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, H, dq_addr, x_lmem, gate_f, TiuPrec::Fp32));

                    load_half(jb, /*is_up=*/true, 0u);
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, H, dq_addr, x_lmem, up_f, TiuPrec::Fp32));

                    if (cfg.has_gate_up_scale) {
                        const uint32_t sc_bc = sc_bc_base + jb.s * sc_one_sz;
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, gate_f, gate_f, sc_bc);
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, up_f, up_f, sc_bc);
                    }
                    emit_lmem_fp32_situ(st, jb.tn, 1u, gate_f, up_f, out_f,
                                        cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, out_bf[0], out_f);
                    store_out(jb, out_bf[0]);
                }
            }
        }
    }

    cmd_buf.emit_all_cores_barrier(msg++);

    // ---- Phase 2: down_exps GDMA_gather + FP32 weighted reduce across top_k ----
    {
        const auto& sl = cfg.down_sliced;
        const uint32_t gs = cfg.down_group_size;
        const uint32_t ng_exp = N_exp / gs;
        const uint32_t p0 = plane0_k_bytes(N_exp, cfg.down_bits);
        const uint32_t p1 = plane1_k_bytes(N_exp, cfg.down_bits);

        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_n_cores(H, num_cores, h_start, h_len);
        const uint32_t max_core_h = *std::max_element(h_len, h_len + num_cores);

        const uint32_t act_row_sz = align64(lmem_tensor_bytes(1u, N_exp, TiuPrec::Bf16));
        const uint32_t idx_sz = lmem_tensor_bytes(1u, K_slots * 8u, TiuPrec::Int32);
        const uint32_t wt_sz = lmem_tensor_bytes(1u, K_slots * 8u, TiuPrec::Fp32);
        const uint32_t ds_s0_sz = cfg.has_down_scale ? lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32) : 0u;
        const uint32_t ws_one_sz = align64(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        const uint32_t ws_all_sz = K_slots * ws_one_sz;
        const bool preload_acts = (static_cast<uint64_t>(K_slots) * act_row_sz <= 65536ULL);
        const uint32_t act_tot_sz = preload_acts ? (K_slots * act_row_sz) : act_row_sz;

        auto calc_p2 = [&](uint32_t tn, bool db) {
            const uint32_t wq_set = align64(div_up(tn, kNpuNum) * u8_eu_stride(p0)) +
                                    (p1 ? align64(div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u) +
                                    align64(div_up(tn, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
            return align64(act_tot_sz) + align64(idx_sz) + align64(wt_sz) + align64(ds_s0_sz) +
                   (db ? 2u : 1u) * wq_set +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Int8)) +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Bf16)) +
                   (db ? 2u : 1u) * align64(lmem_tensor_bytes(tn, 1u, TiuPrec::Bf16)) +
                   2u * align64(lmem_tensor_bytes(tn, 1u, TiuPrec::Fp32)) +
                   align64(ws_all_sz);
        };
        uint32_t tn_cap = std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_h));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        while (tn_cap > kNpuNum && calc_p2(tn_cap, false) > kLaneSize) {
            tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
        }
        const bool use_db = (preload_acts && calc_p2(tn_cap, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t act_base = alloc(act_tot_sz);
        const uint32_t idx_lmem = alloc(idx_sz);
        const uint32_t wt_lmem = alloc(wt_sz);
        const uint32_t ds_s0_lmem = cfg.has_down_scale ? alloc(ds_s0_sz) : 0u;
        uint32_t w_addr[2] = {0, 0}, whi_addr[2] = {0, 0}, q_addr[2] = {0, 0};
        for (uint32_t b = 0; b < (use_db ? 2u : 1u); ++b) {
            w_addr[b] = alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p0));
            whi_addr[b] = p1 ? alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p1)) : 0u;
            q_addr[b] = alloc(div_up(tn_cap, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
        }
        if (!use_db) {
            w_addr[1] = w_addr[0];
            whi_addr[1] = whi_addr[0];
            q_addr[1] = q_addr[0];
        }
        const uint32_t u8q_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Int8));
        const uint32_t dq_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Bf16));
        const uint32_t out_bf[2] = {
            alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16)),
            use_db ? alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t out_bf1 = use_db ? out_bf[1] : out_bf[0];
        const uint32_t part_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t acc_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t ws_bc_base = alloc(ws_all_sz);
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("SituMoe Phase 2 LMEM overflow");
        }

        const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
        struct P2Job { uint32_t h_abs, tn, s, tile_idx; bool is_first_s, is_last_s; };
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (h_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, K_slots * 8u, K_slots * 8u, DmaFormat::Int32,
                                           cfg.tag_act, cfg.offset_top_idx_eu, idx_lmem));
            st.emit_dma_tensor(make_s2l_2d(1u, K_slots * 8u, K_slots * 8u, DmaFormat::Fp32,
                                           cfg.tag_act, cfg.offset_top_w_eu, wt_lmem));

            for (uint32_t s = 0; s < K_slots; ++s) {
                const uint32_t cur_idx = idx_lmem + s * kEuBytes;
                const uint32_t cur_wt = wt_lmem + s * kEuBytes;
                const uint32_t ws_bc = ws_bc_base + s * ws_one_sz;
                if (cfg.has_down_scale) {
                    DmaGatherDesc ds_d;
                    ds_d.stride_enable = 1;
                    ds_d.src_data_format = DmaFormat::Fp32;
                    ds_d.src_csize = 1;
                    ds_d.src_hsize = cfg.n_experts;
                    ds_d.src_wsize = 1;
                    ds_d.src_cstride = cfg.n_experts;
                    ds_d.src_hstride = 1;
                    ds_d.dst_csize = 1;
                    ds_d.dst_hsize = 1;
                    ds_d.dst_wsize = 1;
                    ds_d.dst_cstride = 1;
                    ds_d.dst_hstride = 1;
                    ds_d.index_csize = 1;
                    ds_d.index_hsize = 1;
                    ds_d.index_cstride = 1;
                    ds_d.src_addr = make_tagged_addr(cfg.tag_aux, cfg.offset_down_scale);
                    ds_d.dst_addr = make_lmem_dma_addr(ds_s0_lmem);
                    ds_d.index_addr = make_lmem_dma_addr(cur_idx);
                    st.emit_dma_gather(ds_d);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, ds_s0_lmem, ds_s0_lmem, cur_wt);
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, ws_bc, ds_s0_lmem);
                } else {
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, ws_bc, cur_wt);
                }
                if (preload_acts) {
                    const uint64_t act_off = cfg.offset_moe_act + static_cast<uint64_t>(s) * N_exp * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(1u, N_exp, N_exp, DmaFormat::Bf16,
                                                   cfg.tag_act, act_off, act_base + s * act_row_sz));
                }
            }

            std::vector<P2Job> jobs;
            jobs.reserve(K_slots * 4u);
            uint32_t lh = 0;
            uint32_t tidx = 0;
            while (lh < h_len[c]) {
                const uint32_t h_abs = h_start[c] + lh;
                const uint32_t ln_in = h_abs % sl.slice_n;
                const uint32_t tn = std::min({tn_cap, h_len[c] - lh, sl.slice_n - ln_in});
                for (uint32_t s = 0; s < K_slots; ++s) {
                    jobs.push_back({h_abs, tn, s, tidx, s == 0u, s + 1u == K_slots});
                }
                lh += tn;
                tidx++;
            }

            auto load_down = [&](const P2Job& jb, uint32_t buf) {
                const uint32_t s_id = jb.h_abs / sl.slice_n;
                const uint32_t ln_in = jb.h_abs % sl.slice_n;
                const uint32_t cur_idx = idx_lmem + jb.s * kEuBytes;
                const bool use_bm = can_use_block_major_gather(sl, jb.tn, p0, p1, ng_exp, cfg.down_sym_zp);
                if (use_bm) {
                    st.emit_dma_gather(make_s2l_gather_block_major_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_down_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr[buf]));
                    if (p1) {
                        st.emit_dma_gather(make_s2l_gather_block_major_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_down_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr[buf]));
                    }
                    st.emit_dma_gather(make_s2l_gather_block_major_scale(
                        jb.tn, ng_exp, sl.q_exp_stride, sl.n_experts, cfg.down_sym_zp,
                        cfg.tag_down_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr[buf]));
                } else {
                    st.emit_dma_gather(make_s2l_gather_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_down_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr[buf], lm_sn));
                    if (p1) {
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_down_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr[buf], lm_sn));
                    }
                    st.emit_dma_gather(make_s2l_gather_scale(
                        jb.tn, ng_exp, sl.q_exp_stride, sl.n_experts, cfg.down_sym_zp,
                        cfg.tag_down_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr[buf], lm_sn));
                }
            };

            auto store_h = [&](const P2Job& jb, uint32_t src_bf) {
                const uint64_t dst_off = cfg.offset_out + static_cast<uint64_t>(jb.h_abs) * 2ULL;
                if (can_use_block_major_gather(sl, jb.tn, p0, p1, ng_exp, cfg.down_sym_zp)) {
                    st.emit_dma_tensor(make_l2s_block_major_vec_bf16(jb.tn, src_bf, cfg.tag_act, dst_off));
                    return;
                }
                DmaTensorDesc sd;
                sd.stride_enable = 1;
                sd.src_data_format = DmaFormat::Bf16;
                sd.src_nsize = 1;
                sd.src_csize = static_cast<uint16_t>(jb.tn);
                sd.src_hsize = 1;
                sd.src_wsize = 1;
                sd.src_nstride = div_up(jb.tn, kNpuNum) * 16u;
                sd.src_cstride = 16u;
                sd.src_hstride = 16u;
                sd.src_wstride = 1;
                sd.dst_nsize = 1;
                sd.dst_csize = static_cast<uint16_t>(jb.tn);
                sd.dst_hsize = 1;
                sd.dst_wsize = 1;
                sd.dst_nstride = jb.tn;
                sd.dst_cstride = 1;
                sd.dst_hstride = 1;
                sd.dst_wstride = 1;
                sd.src_addr = make_lmem_dma_addr(src_bf);
                sd.dst_addr = make_tagged_addr(cfg.tag_act, dst_off);
                st.emit_dma_tensor(sd);
            };

            if (use_db && !jobs.empty()) {
                load_down(jobs[0], 0u);
                bool pending_store = false;
                P2Job pending_job{};
                uint32_t pending_bf = out_bf[0];
                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    const uint32_t cur_b = static_cast<uint32_t>(ji & 1u);
                    const uint32_t nxt_b = cur_b ^ 1u;
                    const uint32_t act_cur = act_base + jb.s * act_row_sz;
                    const uint32_t ws_bc = ws_bc_base + jb.s * ws_one_sz;
                    const uint32_t cur_out = (jb.tile_idx & 1u) ? out_bf1 : out_bf[0];

                    st.parallel_begin();
                    if (pending_store) {
                        store_h(pending_job, pending_bf);
                        pending_store = false;
                    }
                    if (ji + 1u < jobs.size()) {
                        load_down(jobs[ji + 1u], nxt_b);
                    }
                    emit_dequant_weight_tile_loop(st, jb.tn, N_exp, gs, cfg.down_bits, false,
                                                  w_addr[cur_b], whi_addr[cur_b], u8q_addr, q_addr[cur_b], dq_addr,
                                                  cfg.down_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, N_exp, dq_addr, act_cur, part_f, TiuPrec::Fp32));
                    if (jb.is_first_s) {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, acc_f, part_f, ws_bc);
                    } else {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, part_f, part_f, ws_bc);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, jb.tn, 1u, acc_f, acc_f, part_f);
                    }
                    if (jb.is_last_s) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, cur_out, acc_f);
                        pending_store = true;
                        pending_job = jb;
                        pending_bf = cur_out;
                    }
                    st.parallel_end();
                }
                if (pending_store) {
                    store_h(pending_job, pending_bf);
                }
            } else {
                for (const auto& jb : jobs) {
                    const uint32_t act_cur = preload_acts ? (act_base + jb.s * act_row_sz) : act_base;
                    const uint32_t ws_bc = ws_bc_base + jb.s * ws_one_sz;
                    if (!preload_acts) {
                        const uint64_t act_off = cfg.offset_moe_act + static_cast<uint64_t>(jb.s) * N_exp * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(1u, N_exp, N_exp, DmaFormat::Bf16,
                                                       cfg.tag_act, act_off, act_cur));
                    }
                    load_down(jb, 0u);
                    emit_dequant_weight_tile_loop(st, jb.tn, N_exp, gs, cfg.down_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.down_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, N_exp, dq_addr, act_cur, part_f, TiuPrec::Fp32));
                    if (jb.is_first_s) {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, acc_f, part_f, ws_bc);
                    } else {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, part_f, part_f, ws_bc);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, jb.tn, 1u, acc_f, acc_f, part_f);
                    }
                    if (jb.is_last_s) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, out_bf[0], acc_f);
                        store_h(jb, out_bf[0]);
                    }
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(msg++);
    }
    return peak_lmem;
}

uint32_t emit_situ_moe_cb_union_4core(MultiCoreCmdBuffer& cmd_buf,
                                      const SituMoeCbUnionConfig& cfg,
                                      uint16_t& msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t M = cfg.M;
    const uint32_t U = cfg.U_cap;
    const uint32_t H = cfg.hidden_size;
    const uint32_t N_exp = cfg.ffn_exp_size;
    if (M == 0 || M > 8u || U == 0 || U > 64u || H == 0 || (H % 64u) != 0 ||
        N_exp == 0 || (N_exp % 64u) != 0 ||
        !cfg.gate_up_sliced.enabled() || !cfg.down_sliced.enabled()) {
        throw std::invalid_argument("SituMoeCbUnionConfig: invalid dimensions or unsliced weights");
    }
    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    uint32_t peak_lmem = 0;

    // ---- Phase 1: Union gate_up_exps GDMA_gather + SiTU across M tokens -> moe_act[U, M, N_exp] ----
    // Uses non-transposed MM2(NT, X[M, H], dq[tn, H]) -> [M, tn]: zero transpose, direct 2D L2S!
    {
        const auto& sl = cfg.gate_up_sliced;
        if ((N_exp % sl.slice_n) != 0) {
            throw std::invalid_argument("SituMoeCbUnionConfig: ffn_exp_size must be multiple of gate_up slice_n");
        }
        const uint32_t gs = cfg.gate_up_group_size;
        const uint32_t ng_h = H / gs;
        const uint32_t p0 = plane0_k_bytes(H, cfg.gate_up_bits);
        const uint32_t p1 = plane1_k_bytes(H, cfg.gate_up_bits);

        uint32_t exp_n_start[kCoreNum] = {0}, exp_n_len[kCoreNum] = {0};
        partition_n_cores(N_exp, num_cores, exp_n_start, exp_n_len);
        const uint32_t max_core_n = *std::max_element(exp_n_len, exp_n_len + num_cores);

        const uint32_t x_sz = lmem_tensor_bytes(M, H, TiuPrec::Bf16);
        const uint32_t idx_sz = lmem_tensor_bytes(1u, U * 8u, TiuPrec::Int32);
        const uint32_t sc_one_sz = align64(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        const uint32_t sc_all_sz = cfg.has_gate_up_scale ? (U * sc_one_sz) : 0u;
        const uint32_t sc_s0_sz = cfg.has_gate_up_scale ? lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32) : 0u;

        auto calc_p1 = [&](uint32_t tn, bool db) {
            const uint32_t w_sz = div_up(tn, kNpuNum) * u8_eu_stride(p0);
            const uint32_t whi_sz = p1 ? (div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u;
            const uint32_t q_sz = div_up(tn, kNpuNum) * align_up(ng_h * 4u, kEuBytes);
            const uint32_t u8q_sz = lmem_tensor_bytes(tn, H, TiuPrec::Int8);
            const uint32_t dq_sz = lmem_tensor_bytes(tn, H, TiuPrec::Bf16);
            const uint32_t v_f = lmem_tensor_bytes(M, tn, TiuPrec::Fp32);
            const uint32_t v_bf = lmem_tensor_bytes(M, tn, TiuPrec::Bf16);
            const uint32_t wq_set = align64(w_sz) + (p1 ? align64(whi_sz) : 0u) + align64(q_sz);
            return align64(x_sz) + align64(idx_sz) + align64(sc_all_sz) + align64(sc_s0_sz) +
                   (db ? 2u : 1u) * wq_set +
                   align64(u8q_sz) + align64(dq_sz) + 8u * align64(v_f) +
                   (db ? 3u : 2u) * align64(v_bf);
        };
        uint32_t tn_cap = std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_n));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        while (tn_cap > kNpuNum && calc_p1(tn_cap, false) > kLaneSize) {
            tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
        }
        const bool use_db = (calc_p1(tn_cap, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_lmem = alloc(x_sz);
        const uint32_t idx_lmem = alloc(idx_sz);
        const uint32_t sc_s0_lmem = cfg.has_gate_up_scale ? alloc(sc_s0_sz) : 0u;
        const uint32_t sc_bc_base = cfg.has_gate_up_scale ? alloc(sc_all_sz) : 0u;
        uint32_t w_addr[2] = {0, 0}, whi_addr[2] = {0, 0}, q_addr[2] = {0, 0};
        for (uint32_t b = 0; b < (use_db ? 2u : 1u); ++b) {
            w_addr[b] = alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p0));
            whi_addr[b] = p1 ? alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p1)) : 0u;
            q_addr[b] = alloc(div_up(tn_cap, kNpuNum) * align_up(ng_h * 4u, kEuBytes));
        }
        if (!use_db) {
            w_addr[1] = w_addr[0];
            whi_addr[1] = whi_addr[0];
            q_addr[1] = q_addr[0];
        }
        const uint32_t u8q_addr = alloc(lmem_tensor_bytes(tn_cap, H, TiuPrec::Int8));
        const uint32_t dq_addr = alloc(lmem_tensor_bytes(tn_cap, H, TiuPrec::Bf16));
        const uint32_t gate_f = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t up_f = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t out_f = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t t0 = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t t1 = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t t2 = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t t3 = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t t4 = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t out_bf[2] = {
            alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Bf16)),
            use_db ? alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t out_bf1 = use_db ? out_bf[1] : out_bf[0];
        const uint32_t unperm_bf = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Bf16));
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("SituMoeCbUnion Phase 1 LMEM overflow");
        }

        const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
        struct P1Job { uint32_t u, n_abs, tn; bool use_bm; };
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (exp_n_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(M, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_norm_x, x_lmem));
            st.emit_dma_tensor(make_s2l_2d(1u, U * 8u, U * 8u, DmaFormat::Int32,
                                           cfg.tag_dyn, cfg.offset_uniq_idx_eu, idx_lmem));

            if (cfg.has_gate_up_scale) {
                for (uint32_t u = 0; u < U; ++u) {
                    const uint32_t cur_idx = idx_lmem + u * kEuBytes;
                    DmaGatherDesc gs_d;
                    gs_d.stride_enable = 1;
                    gs_d.src_data_format = DmaFormat::Fp32;
                    gs_d.src_csize = 1;
                    gs_d.src_hsize = cfg.n_experts;
                    gs_d.src_wsize = 1;
                    gs_d.src_cstride = cfg.n_experts;
                    gs_d.src_hstride = 1;
                    gs_d.dst_csize = 1;
                    gs_d.dst_hsize = 1;
                    gs_d.dst_wsize = 1;
                    gs_d.dst_cstride = 1;
                    gs_d.dst_hstride = 1;
                    gs_d.index_csize = 1;
                    gs_d.index_hsize = 1;
                    gs_d.index_cstride = 1;
                    gs_d.src_addr = make_tagged_addr(cfg.tag_gate_up_scale, cfg.offset_gate_up_scale);
                    gs_d.dst_addr = make_lmem_dma_addr(sc_s0_lmem);
                    gs_d.index_addr = make_lmem_dma_addr(cur_idx);
                    st.emit_dma_gather(gs_d);
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, sc_bc_base + u * sc_one_sz, sc_s0_lmem);
                }
            }

            std::vector<P1Job> jobs;
            jobs.reserve(U * 4u);
            for (uint32_t u = 0; u < U; ++u) {
                uint32_t ln = 0;
                while (ln < exp_n_len[c]) {
                    const uint32_t n_abs = exp_n_start[c] + ln;
                    const uint32_t ln_in = n_abs % sl.slice_n;
                    const uint32_t tn = std::min({tn_cap, exp_n_len[c] - ln, sl.slice_n - ln_in});
                    const bool bm = can_use_block_major_gather(sl, tn, p0, p1, ng_h, cfg.gate_up_sym_zp);
                    jobs.push_back({u, n_abs, tn, bm});
                    ln += tn;
                }
            }

            auto load_half = [&](const P1Job& jb, bool is_up, uint32_t buf) {
                const uint32_t row_abs = is_up ? (N_exp + jb.n_abs) : jb.n_abs;
                const uint32_t s_id = row_abs / sl.slice_n;
                const uint32_t ln_in = row_abs % sl.slice_n;
                const uint32_t cur_idx = idx_lmem + jb.u * kEuBytes;
                if (jb.use_bm) {
                    st.emit_dma_gather(make_s2l_gather_block_major_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_gate_up_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr[buf]));
                    if (p1) {
                        st.emit_dma_gather(make_s2l_gather_block_major_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_gate_up_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr[buf]));
                    }
                    st.emit_dma_gather(make_s2l_gather_block_major_scale(
                        jb.tn, ng_h, sl.q_exp_stride, sl.n_experts, cfg.gate_up_sym_zp,
                        cfg.tag_gate_up_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr[buf]));
                } else {
                    st.emit_dma_gather(make_s2l_gather_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_gate_up_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr[buf], lm_sn));
                    if (p1) {
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_gate_up_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr[buf], lm_sn));
                    }
                    st.emit_dma_gather(make_s2l_gather_scale(
                        jb.tn, ng_h, sl.q_exp_stride, sl.n_experts, cfg.gate_up_sym_zp,
                        cfg.tag_gate_up_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr[buf], lm_sn));
                }
            };

            // Unpermute block_major columns [M, r, 16] -> logical [M, 16, r] in 1 LMEM Ar::Copy (~4ns)!
            auto emit_cast_and_unperm = [&](const P1Job& jb, uint32_t dst_bf) {
                if (jb.use_bm) {
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, M, jb.tn, unperm_bf, out_f);
                    const uint32_t r = jb.tn / kNpuNum;
                    const uint32_t tn_eu = align_up(jb.tn, prec_eu_elems(TiuPrec::Bf16));
                    ArDesc cp;
                    cp.tsk_eu_typ = ArEuType::Copy;
                    cp.tsk_opd_num = 1;
                    cp.opt_res0_prec = TiuPrec::Bf16;
                    cp.opt_opd0_prec = TiuPrec::Bf16;
                    cp.short_res0_str = ShortStride::UserStride;
                    cp.short_opd0_str = ShortStride::UserStride;
                    cp.res0_n = 1;
                    cp.res0_c = static_cast<uint16_t>(M);
                    cp.res0_h = kNpuNum;
                    cp.res0_w = static_cast<uint16_t>(r);
                    cp.res0_c_str = tn_eu;
                    cp.res0_h_str = r;
                    cp.res0_w_str = 1;
                    cp.opd0_c_str = tn_eu;
                    cp.opd0_h_str = 1;
                    cp.opd0_w_str = kNpuNum;
                    cp.res0_addr = dst_bf;
                    cp.opd0_addr = unperm_bf;
                    st.emit_ar(cp);
                } else {
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, M, jb.tn, dst_bf, out_f);
                }
            };

            auto store_out = [&](const P1Job& jb, uint32_t src_bf) {
                const uint64_t dst_off =
                    cfg.offset_moe_act +
                    (static_cast<uint64_t>(jb.u) * M * N_exp + jb.n_abs) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(M, jb.tn, N_exp, DmaFormat::Bf16,
                                               src_bf, cfg.tag_act, dst_off));
            };

            if (use_db && !jobs.empty()) {
                load_half(jobs[0], /*is_up=*/false, 0u);
                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    const uint32_t cur_out = (ji & 1u) ? out_bf1 : out_bf[0];
                    const uint32_t prev_out = (ji & 1u) ? out_bf[0] : out_bf1;

                    st.parallel_begin();
                    if (ji > 0u) {
                        store_out(jobs[ji - 1u], prev_out);
                    }
                    load_half(jb, /*is_up=*/true, 1u);
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, M, jb.tn, jb.tn, H, x_lmem, dq_addr, gate_f, TiuPrec::Fp32));
                    st.parallel_end();

                    st.parallel_begin();
                    if (ji + 1u < jobs.size()) {
                        load_half(jobs[ji + 1u], /*is_up=*/false, 0u);
                    }
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, M, jb.tn, jb.tn, H, x_lmem, dq_addr, up_f, TiuPrec::Fp32));
                    if (cfg.has_gate_up_scale) {
                        const uint32_t sc_bc = sc_bc_base + jb.u * sc_one_sz;
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, gate_f, gate_f, sc_bc);
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, up_f, up_f, sc_bc);
                    }
                    emit_lmem_fp32_situ(st, M, jb.tn, gate_f, up_f, out_f,
                                        cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                    emit_cast_and_unperm(jb, cur_out);
                    st.parallel_end();
                }
                store_out(jobs.back(), ((jobs.size() - 1u) & 1u) ? out_bf1 : out_bf[0]);
            } else {
                for (const auto& jb : jobs) {
                    load_half(jb, /*is_up=*/false, 0u);
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, M, jb.tn, jb.tn, H, x_lmem, dq_addr, gate_f, TiuPrec::Fp32));
                    load_half(jb, /*is_up=*/true, 0u);
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, M, jb.tn, jb.tn, H, x_lmem, dq_addr, up_f, TiuPrec::Fp32));
                    if (cfg.has_gate_up_scale) {
                        const uint32_t sc_bc = sc_bc_base + jb.u * sc_one_sz;
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, gate_f, gate_f, sc_bc);
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, up_f, up_f, sc_bc);
                    }
                    emit_lmem_fp32_situ(st, M, jb.tn, gate_f, up_f, out_f,
                                        cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                    emit_cast_and_unperm(jb, out_bf[0]);
                    store_out(jb, out_bf[0]);
                }
            }
        }
    }

    cmd_buf.emit_all_cores_barrier(msg++);

    // ---- Phase 2: down_exps GDMA_gather + FP32 weighted accum via route_mat [U, M] -> out [M, H] ----
    // Uses non-transposed MM2(NT, act[M, N_exp], dq[tn, N_exp]) -> [M, tn]: zero transpose, direct 2D L2S!
    {
        const auto& sl = cfg.down_sliced;
        const uint32_t gs = cfg.down_group_size;
        const uint32_t ng_exp = N_exp / gs;
        const uint32_t p0 = plane0_k_bytes(N_exp, cfg.down_bits);
        const uint32_t p1 = plane1_k_bytes(N_exp, cfg.down_bits);

        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_n_cores(H, num_cores, h_start, h_len);
        const uint32_t max_core_h = *std::max_element(h_len, h_len + num_cores);

        const uint32_t act_slot_sz = align64(lmem_tensor_bytes(M, N_exp, TiuPrec::Bf16));
        const uint32_t idx_sz = lmem_tensor_bytes(1u, U * 8u, TiuPrec::Int32);
        const uint32_t rmat_col_sz = align64(lmem_tensor_bytes(M, 1u, TiuPrec::Fp32));
        const uint32_t rmat_all_sz = U * rmat_col_sz;

        auto calc_p2 = [&](uint32_t tn, bool db) {
            const uint32_t wq_set = align64(div_up(tn, kNpuNum) * u8_eu_stride(p0)) +
                                    (p1 ? align64(div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u) +
                                    align64(div_up(tn, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
            return (db ? 2u : 1u) * act_slot_sz + align64(idx_sz) + align64(rmat_all_sz) +
                   (db ? 2u : 1u) * wq_set +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Int8)) +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Bf16)) +
                   (db ? 2u : 1u) * align64(lmem_tensor_bytes(M, tn, TiuPrec::Bf16)) +
                   2u * align64(lmem_tensor_bytes(M, tn, TiuPrec::Fp32));
        };
        uint32_t tn_cap = std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_h));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        while (tn_cap > kNpuNum && calc_p2(tn_cap, false) > kLaneSize) {
            tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
        }
        const bool use_db = (calc_p2(tn_cap, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t act_addr[2] = {
            alloc(act_slot_sz),
            use_db ? alloc(act_slot_sz) : 0u,
        };
        const uint32_t act_1 = use_db ? act_addr[1] : act_addr[0];
        const uint32_t idx_lmem = alloc(idx_sz);
        const uint32_t rmat_col_base = alloc(rmat_all_sz);
        uint32_t w_addr[2] = {0, 0}, whi_addr[2] = {0, 0}, q_addr[2] = {0, 0};
        for (uint32_t b = 0; b < (use_db ? 2u : 1u); ++b) {
            w_addr[b] = alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p0));
            whi_addr[b] = p1 ? alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p1)) : 0u;
            q_addr[b] = alloc(div_up(tn_cap, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
        }
        if (!use_db) {
            w_addr[1] = w_addr[0];
            whi_addr[1] = whi_addr[0];
            q_addr[1] = q_addr[0];
        }
        const uint32_t u8q_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Int8));
        const uint32_t dq_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Bf16));
        const uint32_t out_bf[2] = {
            alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Bf16)),
            use_db ? alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t out_bf1 = use_db ? out_bf[1] : out_bf[0];
        const uint32_t part_f = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        const uint32_t acc_f = alloc(lmem_tensor_bytes(M, tn_cap, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("SituMoeCbUnion Phase 2 LMEM overflow");
        }

        const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
        struct P2Job { uint32_t h_abs, tn, u, tile_idx; bool is_first_u, is_last_u; };
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (h_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, U * 8u, U * 8u, DmaFormat::Int32,
                                           cfg.tag_dyn, cfg.offset_uniq_idx_eu, idx_lmem));
            // Load route_mat[u, 0..M-1] directly into [M, 1] column (lane m holds route_mat[u, m])!
            for (uint32_t u = 0; u < U; ++u) {
                const uint64_t roff = cfg.offset_route_mat + static_cast<uint64_t>(u) * M * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(M, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_dyn, roff, rmat_col_base + u * rmat_col_sz));
            }

            std::vector<P2Job> jobs;
            jobs.reserve(U * 4u);
            uint32_t lh = 0;
            uint32_t tidx = 0;
            while (lh < h_len[c]) {
                const uint32_t h_abs = h_start[c] + lh;
                const uint32_t ln_in = h_abs % sl.slice_n;
                const uint32_t tn = std::min({tn_cap, h_len[c] - lh, sl.slice_n - ln_in});
                for (uint32_t u = 0; u < U; ++u) {
                    jobs.push_back({h_abs, tn, u, tidx, u == 0u, u + 1u == U});
                }
                lh += tn;
                tidx++;
            }

            auto load_down_and_act = [&](const P2Job& jb, uint32_t buf) {
                const uint32_t s_id = jb.h_abs / sl.slice_n;
                const uint32_t ln_in = jb.h_abs % sl.slice_n;
                const uint32_t cur_idx = idx_lmem + jb.u * kEuBytes;
                const uint32_t act_dst = buf ? act_1 : act_addr[0];
                const uint64_t act_off = cfg.offset_moe_act + static_cast<uint64_t>(jb.u) * M * N_exp * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(M, N_exp, N_exp, DmaFormat::Bf16, cfg.tag_act, act_off, act_dst));
                st.emit_dma_gather(make_s2l_gather_weight(
                    jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                    cfg.tag_down_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                    ln_in, cur_idx, w_addr[buf], lm_sn));
                if (p1) {
                    st.emit_dma_gather(make_s2l_gather_weight(
                        jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                        cfg.tag_down_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                        ln_in, cur_idx, whi_addr[buf], lm_sn));
                }
                st.emit_dma_gather(make_s2l_gather_scale(
                    jb.tn, ng_exp, sl.q_exp_stride, sl.n_experts, cfg.down_sym_zp,
                    cfg.tag_down_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                    ln_in, cur_idx, q_addr[buf], lm_sn));
            };

            auto store_h = [&](const P2Job& jb, uint32_t src_bf) {
                st.emit_dma_tensor(make_l2s_2d(M, jb.tn, H, DmaFormat::Bf16,
                                               src_bf, cfg.tag_act,
                                               cfg.offset_out + static_cast<uint64_t>(jb.h_abs) * 2ULL));
            };

            if (use_db && !jobs.empty()) {
                load_down_and_act(jobs[0], 0u);
                bool pending_store = false;
                P2Job pending_jb{};
                uint32_t pending_bf = out_bf[0];
                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    const uint32_t cur_b = static_cast<uint32_t>(ji & 1u);
                    const uint32_t nxt_b = cur_b ^ 1u;
                    const uint32_t act_cur = cur_b ? act_1 : act_addr[0];
                    const uint32_t rmat_col = rmat_col_base + jb.u * rmat_col_sz;
                    const uint32_t cur_out = (jb.tile_idx & 1u) ? out_bf1 : out_bf[0];

                    st.parallel_begin();
                    if (pending_store) {
                        store_h(pending_jb, pending_bf);
                        pending_store = false;
                    }
                    if (ji + 1u < jobs.size()) {
                        load_down_and_act(jobs[ji + 1u], nxt_b);
                    }
                    emit_dequant_weight_tile_loop(st, jb.tn, N_exp, gs, cfg.down_bits, false,
                                                  w_addr[cur_b], whi_addr[cur_b], u8q_addr, q_addr[cur_b], dq_addr,
                                                  cfg.down_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, M, jb.tn, jb.tn, N_exp, act_cur, dq_addr, part_f, TiuPrec::Fp32));
                    if (jb.is_first_u) {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, acc_f, part_f, rmat_col);
                    } else {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, part_f, part_f, rmat_col);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, M, jb.tn, acc_f, acc_f, part_f);
                    }
                    if (jb.is_last_u) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, M, jb.tn, cur_out, acc_f);
                        pending_store = true;
                        pending_jb = jb;
                        pending_bf = cur_out;
                    }
                    st.parallel_end();
                }
                if (pending_store) {
                    store_h(pending_jb, pending_bf);
                }
            } else {
                for (const auto& jb : jobs) {
                    const uint32_t rmat_col = rmat_col_base + jb.u * rmat_col_sz;
                    load_down_and_act(jb, 0u);
                    emit_dequant_weight_tile_loop(st, jb.tn, N_exp, gs, cfg.down_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.down_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, M, jb.tn, jb.tn, N_exp, act_addr[0], dq_addr, part_f, TiuPrec::Fp32));
                    if (jb.is_first_u) {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, acc_f, part_f, rmat_col);
                    } else {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, M, jb.tn, part_f, part_f, rmat_col);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, M, jb.tn, acc_f, acc_f, part_f);
                    }
                    if (jb.is_last_u) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, M, jb.tn, out_bf[0], acc_f);
                        store_h(jb, out_bf[0]);
                    }
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(msg++);
    }
    return peak_lmem;
}

uint32_t emit_situ_moe_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                     const SituMoePrefillConfig& cfg,
                                     const MoeRouteResult& route,
                                     uint16_t& msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t M = cfg.M;
    const uint32_t H = cfg.hidden_size;
    const uint32_t N_exp = cfg.ffn_exp_size;
    const uint32_t top_k = cfg.top_k;
    const uint32_t P = M * top_k;
    if (M == 0 || H == 0 || (H % 64u) != 0 || N_exp == 0 || (N_exp % 64u) != 0 ||
        top_k == 0 || route.gather_tok.size() != P || route.scatter_pos.size() != P) {
        throw std::invalid_argument("SituMoePrefillConfig: invalid dimensions or route");
    }

    uint32_t peak_lmem = 0;

    // Stage 1: Gather norm_x [M, H] -> packed_in [P, H]
    {
        uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
        partition_rows_cores(P, num_cores, p_start, p_len);
        const uint32_t w_lane = H / kNpuNum;
        const bool indexed = (cfg.offset_gather_tok != UINT64_MAX && H <= UINT16_MAX);
        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t pb = p_start[c], pl = p_len[c];
            if (pl == 0) continue;
            auto& st = cmd_buf.core(c);
            if (indexed) {
                DmaGatherDesc gd;
                gd.src_data_format = DmaFormat::Bf16;
                gd.src_hstride = gd.dst_hstride = gd.src_wsize = gd.dst_wsize = static_cast<uint16_t>(H);
                gd.src_hsize = M;
                gd.dst_hsize = gd.index_hsize = pl;
                gd.src_cstride = H * M;
                gd.dst_cstride = H * pl;
                gd.index_cstride = pl;
                gd.src_addr = make_tagged_addr(cfg.tag_act, cfg.offset_norm_x);
                gd.dst_addr = make_tagged_addr(cfg.tag_act, cfg.offset_packed_in + static_cast<uint64_t>(pb) * H * 2ULL);
                gd.index_addr = make_tagged_addr(cfg.tag_act, cfg.offset_gather_tok + static_cast<uint64_t>(pb) * 4ULL);
                st.emit_dma_gather(gd);
            } else {
                for (uint32_t i = 0; i < pl; ++i) {
                    const uint32_t tok = route.gather_tok[pb + i];
                    st.emit_dma_tensor(make_s2l_3d_16lane_strided(
                        1u, w_lane, H, DmaFormat::Bf16,
                        cfg.tag_act, cfg.offset_norm_x + static_cast<uint64_t>(tok) * H * 2ULL, 0u));
                    st.emit_dma_tensor(make_l2s_3d_16lane_strided(
                        1u, w_lane, H, DmaFormat::Bf16,
                        0u, cfg.tag_act, cfg.offset_packed_in + static_cast<uint64_t>(pb + i) * H * 2ULL));
                }
            }
        }
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    // Stage 2: Cross-bucket double-buffered gate_up + per-expert FP32 gate_up_scale + SiTU -> packed_act [P, N_exp]
    {
        const auto& sl = cfg.gate_up_sliced;
        const bool sliced = sl.enabled();
        const uint32_t gs = cfg.gate_up_group_size;
        const uint32_t ng_h = H / gs;
        const uint32_t p0 = plane0_k_bytes(H, cfg.gate_up_bits);
        const uint32_t p1 = plane1_k_bytes(H, cfg.gate_up_bits);
        const uint32_t max_bm = [&]() {
            uint32_t mx = 1u;
            for (const auto& b : route.buckets) mx = std::max(mx, b.count);
            return std::min<uint32_t>(mx, 128u);
        }();

        uint32_t exp_n_start[kCoreNum] = {0}, exp_n_len[kCoreNum] = {0};
        partition_n_cores(N_exp, num_cores, exp_n_start, exp_n_len);
        const uint32_t max_core_n = *std::max_element(exp_n_len, exp_n_len + num_cores);

        auto calc_s2 = [&](uint32_t tn, uint32_t tm, bool db, bool full_db) {
            const uint32_t wq_set = align64(div_up(tn, kNpuNum) * u8_eu_stride(p0)) +
                                    (p1 ? align64(div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u) +
                                    align64(div_up(tn, kNpuNum) * align_up(ng_h * 4u, kEuBytes));
            const uint32_t dq_region = align64(lmem_tensor_bytes(tn, H, TiuPrec::Int8)) +
                                       align64(lmem_tensor_bytes(tn, H, TiuPrec::Bf16));
            const uint32_t situ_region = 6u * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32));
            return (full_db ? 2u : 1u) * align64(lmem_tensor_bytes(tm, H, TiuPrec::Bf16)) +
                   (db ? 2u : 1u) * wq_set +
                   std::max(dq_region, situ_region) +
                   2u * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32)) +
                   (full_db ? 2u : 1u) * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16));
        };
        uint32_t tn_cap = sliced ? std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_n))
                                 : std::max<uint32_t>(kNpuNum, std::min<uint32_t>(64u, max_core_n));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        uint32_t tm_cap = max_bm;
        while (calc_s2(tn_cap, tm_cap, false, false) > kLaneSize) {
            if (tn_cap > kNpuNum) tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
            else if (tm_cap > 1u) tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);
            else break;
        }
        const bool use_db = (calc_s2(tn_cap, tm_cap, true, false) <= kLaneSize);
        const bool full_db = use_db && (calc_s2(tn_cap, tm_cap, true, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_lmem[2] = {
            alloc(lmem_tensor_bytes(tm_cap, H, TiuPrec::Bf16)),
            full_db ? alloc(lmem_tensor_bytes(tm_cap, H, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t x_lmem1 = full_db ? x_lmem[1] : x_lmem[0];
        uint32_t w_addr[2] = {0, 0}, whi_addr[2] = {0, 0}, q_addr[2] = {0, 0};
        for (uint32_t b = 0; b < (use_db ? 2u : 1u); ++b) {
            w_addr[b] = alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p0));
            whi_addr[b] = p1 ? alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p1)) : 0u;
            q_addr[b] = alloc(div_up(tn_cap, kNpuNum) * align_up(ng_h * 4u, kEuBytes));
        }
        if (!use_db) {
            w_addr[1] = w_addr[0];
            whi_addr[1] = whi_addr[0];
            q_addr[1] = q_addr[0];
        }
        const uint32_t u8q_sz = align64(lmem_tensor_bytes(tn_cap, H, TiuPrec::Int8));
        const uint32_t dq_sz = align64(lmem_tensor_bytes(tn_cap, H, TiuPrec::Bf16));
        const uint32_t f_blk = align64(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
        const uint32_t shared_base = alloc(std::max(u8q_sz + dq_sz, 6u * f_blk));
        const uint32_t u8q_addr = shared_base;
        const uint32_t dq_addr = shared_base + u8q_sz;
        const uint32_t out_f = shared_base + 0u * f_blk;
        const uint32_t t0 = shared_base + 1u * f_blk;
        const uint32_t t1 = shared_base + 2u * f_blk;
        const uint32_t t2 = shared_base + 3u * f_blk;
        const uint32_t t3 = shared_base + 4u * f_blk;
        const uint32_t t4 = shared_base + 5u * f_blk;
        const uint32_t gate_f = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
        const uint32_t up_f = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
        const uint32_t out_bf[2] = {
            alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16)),
            full_db ? alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t out_bf1 = full_db ? out_bf[1] : out_bf[0];
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("SituMoePrefill Stage 2 LMEM overflow");
        }

        auto load_gu_tile = [&](CoreCmdStream& st, uint32_t eid, uint32_t row_abs, uint32_t tn, uint32_t buf) {
            if (sliced) {
                const uint32_t s_id = row_abs / sl.slice_n;
                const uint32_t ln_in = row_abs % sl.slice_n;
                const uint64_t w0_off = sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride +
                                        static_cast<uint64_t>(eid) * sl.w0_exp_stride;
                const uint64_t q_off = sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride +
                                       static_cast<uint64_t>(eid) * sl.q_exp_stride;
                if (sl.lane_major) {
                    st.emit_dma_tensor(make_s2l_weight_lane_major(
                        tn, sl.slice_n, p0, cfg.tag_gate_up_weights,
                        w0_off + static_cast<uint64_t>(ln_in / kNpuNum) * p0, w_addr[buf]));
                    if (p1) {
                        const uint64_t w1_off = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                                                static_cast<uint64_t>(eid) * sl.w1_exp_stride;
                        st.emit_dma_tensor(make_s2l_weight_lane_major(
                            tn, sl.slice_n, p1, cfg.tag_gate_up_weights,
                            w1_off + static_cast<uint64_t>(ln_in / kNpuNum) * p1, whi_addr[buf]));
                    }
                    st.emit_dma_tensor(make_s2l_scale_lane_major(
                        tn, sl.slice_n, ng_h, cfg.tag_gate_up_weights,
                        q_off + static_cast<uint64_t>(ln_in / kNpuNum) * ng_h * sl.q_elem_bytes,
                        q_addr[buf], cfg.gate_up_sym_zp));
                } else {
                    st.emit_dma_tensor(make_s2l_weight_plane(tn, p0, p0, cfg.tag_gate_up_weights,
                                                             w0_off, ln_in, 0u, w_addr[buf]));
                    if (p1) {
                        const uint64_t w1_off = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                                                static_cast<uint64_t>(eid) * sl.w1_exp_stride;
                        st.emit_dma_tensor(make_s2l_weight_plane(tn, p1, p1, cfg.tag_gate_up_weights,
                                                                 w1_off, ln_in, 0u, whi_addr[buf]));
                    }
                    st.emit_dma_tensor(make_s2l_scale_zp(tn, ng_h, ng_h, cfg.tag_gate_up_weights,
                                                         q_off, ln_in, 0u, q_addr[buf], cfg.gate_up_sym_zp));
                }
            } else {
                const uint64_t ew = cfg.gate_up_w_base + static_cast<uint64_t>(eid) * cfg.gate_up_exp_stride;
                const uint64_t eq = cfg.gate_up_q_base + static_cast<uint64_t>(eid) * cfg.gate_up_exp_stride;
                st.emit_dma_tensor(make_s2l_weight_plane(tn, p0, p0, cfg.tag_gate_up_weights,
                                                         ew, row_abs, 0u, w_addr[buf]));
                if (p1) {
                    const uint64_t ew1 = ew + static_cast<uint64_t>(2u * N_exp) * p0;
                    st.emit_dma_tensor(make_s2l_weight_plane(tn, p1, p1, cfg.tag_gate_up_weights,
                                                             ew1, row_abs, 0u, whi_addr[buf]));
                }
                st.emit_dma_tensor(make_s2l_scale_zp(tn, ng_h, ng_h, cfg.tag_gate_up_weights,
                                                     eq, row_abs, 0u, q_addr[buf], cfg.gate_up_sym_zp));
            }
        };

        struct NTile { uint32_t n_abs, tn; };
        struct S2Job {
            uint32_t eid, p_abs, tm, n_abs, tn, x_slot;
            bool new_x;
            float gu_sc;
        };
        run_for_cores(num_cores, /*parallel=*/(M >= 32u), [&](uint32_t c) {
            if (exp_n_len[c] == 0) return;
            auto& st = cmd_buf.core(c);
            std::vector<NTile> n_tiles;
            {
                uint32_t ln = 0;
                while (ln < exp_n_len[c]) {
                    const uint32_t n_abs = exp_n_start[c] + ln;
                    const uint32_t lim = sliced ? (sl.slice_n - (n_abs % sl.slice_n)) : exp_n_len[c];
                    const uint32_t tn = std::min({tn_cap, exp_n_len[c] - ln, lim});
                    n_tiles.push_back({n_abs, tn});
                    ln += tn;
                }
            }
            if (full_db) {
                std::vector<S2Job> jobs;
                jobs.reserve(route.buckets.size() * n_tiles.size() + 4u);
                uint32_t cur_x_slot = 0;
                bool first_chunk = true;
                for (const auto& bk : route.buckets) {
                    const float gu_sc = cfg.gate_up_scale_host ? cfg.gate_up_scale_host[bk.expert_id] : 1.0f;
                    for (uint32_t r0 = 0; r0 < bk.count; r0 += tm_cap) {
                        const uint32_t tm = std::min(tm_cap, bk.count - r0);
                        const uint32_t p_abs = bk.row_offset + r0;
                        if (!first_chunk) cur_x_slot ^= 1u;
                        first_chunk = false;
                        for (size_t ti = 0; ti < n_tiles.size(); ++ti) {
                            jobs.push_back({bk.expert_id, p_abs, tm, n_tiles[ti].n_abs, n_tiles[ti].tn,
                                            cur_x_slot, ti == 0u, gu_sc});
                        }
                    }
                }
                if (jobs.empty()) return;

                auto store_s2 = [&](const S2Job& jb, uint32_t src_bf) {
                    st.emit_dma_tensor(make_l2s_2d(
                        jb.tm, jb.tn, N_exp, DmaFormat::Bf16, src_bf, cfg.tag_act,
                        cfg.offset_packed_act + (static_cast<uint64_t>(jb.p_abs) * N_exp + jb.n_abs) * 2ULL));
                };

                // Prime job 0 input & gate weights
                st.emit_dma_tensor(make_s2l_2d(jobs[0].tm, H, H, DmaFormat::Bf16,
                                               cfg.tag_act,
                                               cfg.offset_packed_in + static_cast<uint64_t>(jobs[0].p_abs) * H * 2ULL,
                                               x_lmem[0]));
                load_gu_tile(st, jobs[0].eid, jobs[0].n_abs, jobs[0].tn, 0u);

                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    const uint32_t cur_x = jb.x_slot ? x_lmem1 : x_lmem[0];
                    const uint32_t cur_out = (ji & 1u) ? out_bf1 : out_bf[0];
                    const uint32_t prev_out = (ji & 1u) ? out_bf[0] : out_bf1;

                    st.parallel_begin();
                    if (ji > 0u) {
                        store_s2(jobs[ji - 1u], prev_out);
                    }
                    load_gu_tile(st, jb.eid, N_exp + jb.n_abs, jb.tn, 1u);
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tm, jb.tn, jb.tn, H, cur_x, dq_addr, gate_f, TiuPrec::Fp32));
                    st.parallel_end();

                    st.parallel_begin();
                    if (ji + 1u < jobs.size()) {
                        const auto& nj = jobs[ji + 1u];
                        if (nj.new_x) {
                            st.emit_dma_tensor(make_s2l_2d(
                                nj.tm, H, H, DmaFormat::Bf16, cfg.tag_act,
                                cfg.offset_packed_in + static_cast<uint64_t>(nj.p_abs) * H * 2ULL,
                                nj.x_slot ? x_lmem1 : x_lmem[0]));
                        }
                        load_gu_tile(st, nj.eid, nj.n_abs, nj.tn, 0u);
                    }
                    emit_dequant_weight_tile_loop(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tm, jb.tn, jb.tn, H, cur_x, dq_addr, up_f, TiuPrec::Fp32));
                    if (cfg.gate_up_scale_host && jb.gu_sc != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, jb.tm, jb.tn, gate_f, gate_f, f32_bits(jb.gu_sc));
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, jb.tm, jb.tn, up_f, up_f, f32_bits(jb.gu_sc));
                    }
                    emit_lmem_fp32_situ(st, jb.tm, jb.tn, gate_f, up_f, out_f,
                                        cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tm, jb.tn, cur_out, out_f);
                    st.parallel_end();
                }
                store_s2(jobs.back(), ((jobs.size() - 1u) & 1u) ? out_bf1 : out_bf[0]);
            } else {
                for (const auto& bk : route.buckets) {
                    const float gu_sc = cfg.gate_up_scale_host ? cfg.gate_up_scale_host[bk.expert_id] : 1.0f;
                    for (uint32_t r0 = 0; r0 < bk.count; r0 += tm_cap) {
                        const uint32_t tm = std::min(tm_cap, bk.count - r0);
                        const uint32_t p_abs = bk.row_offset + r0;
                        st.emit_dma_tensor(make_s2l_2d(tm, H, H, DmaFormat::Bf16,
                                                       cfg.tag_act,
                                                       cfg.offset_packed_in + static_cast<uint64_t>(p_abs) * H * 2ULL,
                                                       x_lmem[0]));
                        if (use_db && !n_tiles.empty()) {
                            load_gu_tile(st, bk.expert_id, n_tiles[0].n_abs, n_tiles[0].tn, 0u);
                            for (size_t ti = 0; ti < n_tiles.size(); ++ti) {
                                const uint32_t n_abs = n_tiles[ti].n_abs;
                                const uint32_t tn = n_tiles[ti].tn;
                                st.parallel_begin();
                                load_gu_tile(st, bk.expert_id, N_exp + n_abs, tn, 1u);
                                emit_dequant_weight_tile_loop(st, tn, H, gs, cfg.gate_up_bits, false,
                                                              w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                              cfg.gate_up_sym_zp);
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, H, x_lmem[0], dq_addr, gate_f, TiuPrec::Fp32));
                                st.parallel_end();

                                st.parallel_begin();
                                if (ti + 1u < n_tiles.size()) {
                                    load_gu_tile(st, bk.expert_id, n_tiles[ti + 1u].n_abs, n_tiles[ti + 1u].tn, 0u);
                                }
                                emit_dequant_weight_tile_loop(st, tn, H, gs, cfg.gate_up_bits, false,
                                                              w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_addr,
                                                              cfg.gate_up_sym_zp);
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, H, x_lmem[0], dq_addr, up_f, TiuPrec::Fp32));
                                if (cfg.gate_up_scale_host && gu_sc != 1.0f) {
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tn, gate_f, gate_f, f32_bits(gu_sc));
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tn, up_f, up_f, f32_bits(gu_sc));
                                }
                                emit_lmem_fp32_situ(st, tm, tn, gate_f, up_f, out_f,
                                                    cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, out_bf[0], out_f);
                                st.parallel_end();

                                st.emit_dma_tensor(make_l2s_2d(
                                    tm, tn, N_exp, DmaFormat::Bf16, out_bf[0], cfg.tag_act,
                                    cfg.offset_packed_act + (static_cast<uint64_t>(p_abs) * N_exp + n_abs) * 2ULL));
                            }
                        } else {
                            for (const auto& nt : n_tiles) {
                                load_gu_tile(st, bk.expert_id, nt.n_abs, nt.tn, 0u);
                                emit_dequant_weight_tile_loop(st, nt.tn, H, gs, cfg.gate_up_bits, false,
                                                              w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                              cfg.gate_up_sym_zp);
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, nt.tn, nt.tn, H, x_lmem[0], dq_addr, gate_f, TiuPrec::Fp32));

                                load_gu_tile(st, bk.expert_id, N_exp + nt.n_abs, nt.tn, 0u);
                                emit_dequant_weight_tile_loop(st, nt.tn, H, gs, cfg.gate_up_bits, false,
                                                              w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                              cfg.gate_up_sym_zp);
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, nt.tn, nt.tn, H, x_lmem[0], dq_addr, up_f, TiuPrec::Fp32));

                                if (cfg.gate_up_scale_host && gu_sc != 1.0f) {
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, nt.tn, gate_f, gate_f, f32_bits(gu_sc));
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, nt.tn, up_f, up_f, f32_bits(gu_sc));
                                }
                                emit_lmem_fp32_situ(st, tm, nt.tn, gate_f, up_f, out_f,
                                                    cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, nt.tn, out_bf[0], out_f);
                                st.emit_dma_tensor(make_l2s_2d(
                                    tm, nt.tn, N_exp, DmaFormat::Bf16, out_bf[0], cfg.tag_act,
                                    cfg.offset_packed_act + (static_cast<uint64_t>(p_abs) * N_exp + nt.n_abs) * 2ULL));
                            }
                        }
                    }
                }
            }
        });
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    // Stage 3: Cross-bucket double-buffered down_exps -> packed_out [P, H]
    {
        const auto& sl = cfg.down_sliced;
        const bool sliced = sl.enabled();
        const uint32_t gs = cfg.down_group_size;
        const uint32_t ng_exp = N_exp / gs;
        const uint32_t p0 = plane0_k_bytes(N_exp, cfg.down_bits);
        const uint32_t p1 = plane1_k_bytes(N_exp, cfg.down_bits);
        const uint32_t max_bm = [&]() {
            uint32_t mx = 1u;
            for (const auto& b : route.buckets) mx = std::max(mx, b.count);
            return std::min<uint32_t>(mx, 128u);
        }();

        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_n_cores(H, num_cores, h_start, h_len);
        const uint32_t max_core_h = *std::max_element(h_len, h_len + num_cores);

        auto calc_s3 = [&](uint32_t tn, uint32_t tm, bool db, bool full_db) {
            const uint32_t wq_set = align64(div_up(tn, kNpuNum) * u8_eu_stride(p0)) +
                                    (p1 ? align64(div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u) +
                                    align64(div_up(tn, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
            return (full_db ? 2u : 1u) * align64(lmem_tensor_bytes(tm, N_exp, TiuPrec::Bf16)) +
                   (db ? 2u : 1u) * wq_set +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Int8)) +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Bf16)) +
                   (cfg.down_scale_host ? align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32)) : 0u) +
                   (full_db ? 2u : 1u) * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16));
        };
        uint32_t tn_cap = sliced ? std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_h))
                                 : std::max<uint32_t>(kNpuNum, std::min<uint32_t>(64u, max_core_h));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        uint32_t tm_cap = max_bm;
        while (calc_s3(tn_cap, tm_cap, false, false) > kLaneSize) {
            if (tn_cap > kNpuNum) tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
            else if (tm_cap > 1u) tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);
            else break;
        }
        const bool use_db = (calc_s3(tn_cap, tm_cap, true, false) <= kLaneSize);
        const bool full_db = use_db && (calc_s3(tn_cap, tm_cap, true, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t a_lmem[2] = {
            alloc(lmem_tensor_bytes(tm_cap, N_exp, TiuPrec::Bf16)),
            full_db ? alloc(lmem_tensor_bytes(tm_cap, N_exp, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t a_lmem1 = full_db ? a_lmem[1] : a_lmem[0];
        uint32_t w_addr[2] = {0, 0}, whi_addr[2] = {0, 0}, q_addr[2] = {0, 0};
        for (uint32_t b = 0; b < (use_db ? 2u : 1u); ++b) {
            w_addr[b] = alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p0));
            whi_addr[b] = p1 ? alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p1)) : 0u;
            q_addr[b] = alloc(div_up(tn_cap, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
        }
        if (!use_db) {
            w_addr[1] = w_addr[0];
            whi_addr[1] = whi_addr[0];
            q_addr[1] = q_addr[0];
        }
        const uint32_t u8q_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Int8));
        const uint32_t dq_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Bf16));
        const uint32_t y_f = cfg.down_scale_host ? alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32)) : 0u;
        const uint32_t y_bf[2] = {
            alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16)),
            full_db ? alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16)) : 0u,
        };
        const uint32_t y_bf1 = full_db ? y_bf[1] : y_bf[0];
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("SituMoePrefill Stage 3 LMEM overflow");
        }

        auto load_dn_tile = [&](CoreCmdStream& st, uint32_t eid, uint32_t h_abs, uint32_t tn, uint32_t buf) {
            if (sliced) {
                const uint32_t s_id = h_abs / sl.slice_n;
                const uint32_t ln_in = h_abs % sl.slice_n;
                const uint64_t w0_off = sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride +
                                        static_cast<uint64_t>(eid) * sl.w0_exp_stride;
                const uint64_t q_off = sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride +
                                       static_cast<uint64_t>(eid) * sl.q_exp_stride;
                if (sl.lane_major) {
                    st.emit_dma_tensor(make_s2l_weight_lane_major(
                        tn, sl.slice_n, p0, cfg.tag_down_weights,
                        w0_off + static_cast<uint64_t>(ln_in / kNpuNum) * p0, w_addr[buf]));
                    if (p1) {
                        const uint64_t w1_off = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                                                static_cast<uint64_t>(eid) * sl.w1_exp_stride;
                        st.emit_dma_tensor(make_s2l_weight_lane_major(
                            tn, sl.slice_n, p1, cfg.tag_down_weights,
                            w1_off + static_cast<uint64_t>(ln_in / kNpuNum) * p1, whi_addr[buf]));
                    }
                    st.emit_dma_tensor(make_s2l_scale_lane_major(
                        tn, sl.slice_n, ng_exp, cfg.tag_down_weights,
                        q_off + static_cast<uint64_t>(ln_in / kNpuNum) * ng_exp * sl.q_elem_bytes,
                        q_addr[buf], cfg.down_sym_zp));
                } else {
                    st.emit_dma_tensor(make_s2l_weight_plane(tn, p0, p0, cfg.tag_down_weights,
                                                             w0_off, ln_in, 0u, w_addr[buf]));
                    if (p1) {
                        const uint64_t w1_off = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                                                static_cast<uint64_t>(eid) * sl.w1_exp_stride;
                        st.emit_dma_tensor(make_s2l_weight_plane(tn, p1, p1, cfg.tag_down_weights,
                                                                 w1_off, ln_in, 0u, whi_addr[buf]));
                    }
                    st.emit_dma_tensor(make_s2l_scale_zp(tn, ng_exp, ng_exp, cfg.tag_down_weights,
                                                         q_off, ln_in, 0u, q_addr[buf], cfg.down_sym_zp));
                }
            } else {
                const uint64_t ew = cfg.down_w_base + static_cast<uint64_t>(eid) * cfg.down_exp_stride;
                const uint64_t eq = cfg.down_q_base + static_cast<uint64_t>(eid) * cfg.down_exp_stride;
                st.emit_dma_tensor(make_s2l_weight_plane(tn, p0, p0, cfg.tag_down_weights,
                                                         ew, h_abs, 0u, w_addr[buf]));
                if (p1) {
                    const uint64_t ew1 = ew + static_cast<uint64_t>(H) * p0;
                    st.emit_dma_tensor(make_s2l_weight_plane(tn, p1, p1, cfg.tag_down_weights,
                                                             ew1, h_abs, 0u, whi_addr[buf]));
                }
                st.emit_dma_tensor(make_s2l_scale_zp(tn, ng_exp, ng_exp, cfg.tag_down_weights,
                                                     eq, h_abs, 0u, q_addr[buf], cfg.down_sym_zp));
            }
        };

        struct HTile { uint32_t h_abs, tn; };
        struct S3Job {
            uint32_t eid, p_abs, tm, h_abs, tn, a_slot;
            bool new_a;
            float ds_sc;
        };
        run_for_cores(num_cores, /*parallel=*/(M >= 32u), [&](uint32_t c) {
            if (h_len[c] == 0) return;
            auto& st = cmd_buf.core(c);
            std::vector<HTile> h_tiles;
            {
                uint32_t lh = 0;
                while (lh < h_len[c]) {
                    const uint32_t h_abs = h_start[c] + lh;
                    const uint32_t lim = sliced ? (sl.slice_n - (h_abs % sl.slice_n)) : h_len[c];
                    const uint32_t tn = std::min({tn_cap, h_len[c] - lh, lim});
                    h_tiles.push_back({h_abs, tn});
                    lh += tn;
                }
            }
            if (full_db) {
                std::vector<S3Job> jobs;
                jobs.reserve(route.buckets.size() * h_tiles.size() + 4u);
                uint32_t cur_a_slot = 0;
                bool first_chunk = true;
                for (const auto& bk : route.buckets) {
                    const float ds_sc = cfg.down_scale_host ? cfg.down_scale_host[bk.expert_id] : 1.0f;
                    for (uint32_t r0 = 0; r0 < bk.count; r0 += tm_cap) {
                        const uint32_t tm = std::min(tm_cap, bk.count - r0);
                        const uint32_t p_abs = bk.row_offset + r0;
                        if (!first_chunk) cur_a_slot ^= 1u;
                        first_chunk = false;
                        for (size_t ti = 0; ti < h_tiles.size(); ++ti) {
                            jobs.push_back({bk.expert_id, p_abs, tm, h_tiles[ti].h_abs, h_tiles[ti].tn,
                                            cur_a_slot, ti == 0u, ds_sc});
                        }
                    }
                }
                if (jobs.empty()) return;

                auto store_s3 = [&](const S3Job& jb, uint32_t src_bf) {
                    st.emit_dma_tensor(make_l2s_2d(
                        jb.tm, jb.tn, H, DmaFormat::Bf16, src_bf, cfg.tag_act,
                        cfg.offset_packed_out + (static_cast<uint64_t>(jb.p_abs) * H + jb.h_abs) * 2ULL));
                };

                st.emit_dma_tensor(make_s2l_2d(jobs[0].tm, N_exp, N_exp, DmaFormat::Bf16,
                                               cfg.tag_act,
                                               cfg.offset_packed_act + static_cast<uint64_t>(jobs[0].p_abs) * N_exp * 2ULL,
                                               a_lmem[0]));
                load_dn_tile(st, jobs[0].eid, jobs[0].h_abs, jobs[0].tn, 0u);

                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    const uint32_t cur_b = static_cast<uint32_t>(ji & 1u);
                    const uint32_t nxt_b = cur_b ^ 1u;
                    const uint32_t cur_a = jb.a_slot ? a_lmem1 : a_lmem[0];
                    const uint32_t cur_y = cur_b ? y_bf1 : y_bf[0];
                    const uint32_t prev_y = cur_b ? y_bf[0] : y_bf1;

                    st.parallel_begin();
                    if (ji > 0u) {
                        store_s3(jobs[ji - 1u], prev_y);
                    }
                    if (ji + 1u < jobs.size()) {
                        const auto& nj = jobs[ji + 1u];
                        if (nj.new_a) {
                            st.emit_dma_tensor(make_s2l_2d(
                                nj.tm, N_exp, N_exp, DmaFormat::Bf16, cfg.tag_act,
                                cfg.offset_packed_act + static_cast<uint64_t>(nj.p_abs) * N_exp * 2ULL,
                                nj.a_slot ? a_lmem1 : a_lmem[0]));
                        }
                        load_dn_tile(st, nj.eid, nj.h_abs, nj.tn, nxt_b);
                    }
                    emit_dequant_weight_tile_loop(st, jb.tn, N_exp, gs, cfg.down_bits, false,
                                                  w_addr[cur_b], whi_addr[cur_b], u8q_addr, q_addr[cur_b], dq_addr,
                                                  cfg.down_sym_zp);
                    if (cfg.down_scale_host && jb.ds_sc != 1.0f) {
                        st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tm, jb.tn, jb.tn, N_exp, cur_a, dq_addr, y_f, TiuPrec::Fp32));
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, jb.tm, jb.tn, y_f, y_f, f32_bits(jb.ds_sc));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tm, jb.tn, cur_y, y_f);
                    } else {
                        st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tm, jb.tn, jb.tn, N_exp, cur_a, dq_addr, cur_y, TiuPrec::Bf16));
                    }
                    st.parallel_end();
                }
                store_s3(jobs.back(), ((jobs.size() - 1u) & 1u) ? y_bf1 : y_bf[0]);
            } else {
                for (const auto& bk : route.buckets) {
                    const float ds_sc = cfg.down_scale_host ? cfg.down_scale_host[bk.expert_id] : 1.0f;
                    for (uint32_t r0 = 0; r0 < bk.count; r0 += tm_cap) {
                        const uint32_t tm = std::min(tm_cap, bk.count - r0);
                        const uint32_t p_abs = bk.row_offset + r0;
                        st.emit_dma_tensor(make_s2l_2d(tm, N_exp, N_exp, DmaFormat::Bf16,
                                                       cfg.tag_act,
                                                       cfg.offset_packed_act + static_cast<uint64_t>(p_abs) * N_exp * 2ULL,
                                                       a_lmem[0]));
                        if (use_db && !h_tiles.empty()) {
                            load_dn_tile(st, bk.expert_id, h_tiles[0].h_abs, h_tiles[0].tn, 0u);
                            for (size_t ti = 0; ti < h_tiles.size(); ++ti) {
                                const uint32_t h_abs = h_tiles[ti].h_abs;
                                const uint32_t tn = h_tiles[ti].tn;
                                const uint32_t cur_b = static_cast<uint32_t>(ti & 1u);
                                const uint32_t nxt_b = cur_b ^ 1u;

                                st.parallel_begin();
                                if (ti + 1u < h_tiles.size()) {
                                    load_dn_tile(st, bk.expert_id, h_tiles[ti + 1u].h_abs, h_tiles[ti + 1u].tn, nxt_b);
                                }
                                emit_dequant_weight_tile_loop(st, tn, N_exp, gs, cfg.down_bits, false,
                                                              w_addr[cur_b], whi_addr[cur_b], u8q_addr, q_addr[cur_b], dq_addr,
                                                              cfg.down_sym_zp);
                                if (cfg.down_scale_host && ds_sc != 1.0f) {
                                    st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, N_exp, a_lmem[0], dq_addr, y_f, TiuPrec::Fp32));
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tn, y_f, y_f, f32_bits(ds_sc));
                                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, y_bf[0], y_f);
                                } else {
                                    st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, N_exp, a_lmem[0], dq_addr, y_bf[0], TiuPrec::Bf16));
                                }
                                st.parallel_end();

                                st.emit_dma_tensor(make_l2s_2d(
                                    tm, tn, H, DmaFormat::Bf16, y_bf[0], cfg.tag_act,
                                    cfg.offset_packed_out + (static_cast<uint64_t>(p_abs) * H + h_abs) * 2ULL));
                            }
                        } else {
                            for (const auto& ht : h_tiles) {
                                load_dn_tile(st, bk.expert_id, ht.h_abs, ht.tn, 0u);
                                emit_dequant_weight_tile_loop(st, ht.tn, N_exp, gs, cfg.down_bits, false,
                                                              w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                              cfg.down_sym_zp);
                                if (cfg.down_scale_host && ds_sc != 1.0f) {
                                    st.emit_mm2(make_mm2(Mm2EuType::NT, tm, ht.tn, ht.tn, N_exp, a_lmem[0], dq_addr, y_f, TiuPrec::Fp32));
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, ht.tn, y_f, y_f, f32_bits(ds_sc));
                                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, ht.tn, y_bf[0], y_f);
                                } else {
                                    st.emit_mm2(make_mm2(Mm2EuType::NT, tm, ht.tn, ht.tn, N_exp, a_lmem[0], dq_addr, y_bf[0], TiuPrec::Bf16));
                                }
                                st.emit_dma_tensor(make_l2s_2d(
                                    tm, ht.tn, H, DmaFormat::Bf16, y_bf[0], cfg.tag_act,
                                    cfg.offset_packed_out + (static_cast<uint64_t>(p_abs) * H + ht.h_abs) * 2ULL));
                            }
                        }
                    }
                }
            }
        });
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    // Stage 4: Double-buffered weighted scatter-reduce packed_out [P, H] -> out [M, H] (FP32 accum across top_k)
    {
        uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
        partition_rows_cores(M, num_cores, m_start, m_len);
        const uint32_t w_lane = H / kNpuNum;
        const uint32_t row_f32_b = align_up(w_lane, prec_eu_elems(TiuPrec::Fp32)) * 4u;
        const uint32_t row_bf16_b = align_up(w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t bf_in[2] = {alloc(row_bf16_b), alloc(row_bf16_b)};
        const uint32_t bf_out[2] = {alloc(row_bf16_b), alloc(row_bf16_b)};
        const uint32_t f_addr = alloc(row_f32_b);
        const uint32_t acc_addr = alloc(row_f32_b);
        const uint32_t wt_s0 = alloc(lmem_tensor_bytes(1u, top_k, TiuPrec::Fp32));
        const uint32_t wt_bc = alloc(lmem_tensor_bytes(kNpuNum, top_k, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);
        const uint32_t wt_c_str = align_up(top_k, prec_eu_elems(TiuPrec::Fp32));

        run_for_cores(num_cores, /*parallel=*/(M >= 32u), [&](uint32_t c) {
            if (m_len[c] == 0) return;
            auto& st = cmd_buf.core(c);

            auto load_row = [&](uint32_t p, uint32_t dst_bf) {
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(
                    1u, w_lane, H, DmaFormat::Bf16,
                    cfg.tag_act, cfg.offset_packed_out + static_cast<uint64_t>(p) * H * 2ULL, dst_bf));
            };
            auto store_row = [&](uint32_t m, uint32_t src_bf) {
                st.emit_dma_tensor(make_l2s_3d_16lane_strided(
                    1u, w_lane, H, DmaFormat::Bf16,
                    src_bf, cfg.tag_act, cfg.offset_out + static_cast<uint64_t>(m) * H * 2ULL));
            };

            // Prime very first packed_out row
            const uint32_t m0 = m_start[c];
            load_row(route.scatter_pos[m0 * top_k], bf_in[0]);
            uint32_t step = 0u;
            bool has_prev_out = false;
            uint32_t prev_m = 0u;
            uint32_t prev_out_slot = 0u;

            for (uint32_t lm = 0; lm < m_len[c]; ++lm) {
                const uint32_t m = m_start[c] + lm;
                const uint32_t cur_out_slot = lm & 1u;
                st.emit_dma_tensor(make_s2l_2d(1u, top_k, top_k, DmaFormat::Fp32,
                                               cfg.tag_dyn,
                                               cfg.offset_routing_w + static_cast<uint64_t>(m) * top_k * 4ULL,
                                               wt_s0));
                emit_lane_bcast(st, TiuPrec::Fp32, top_k, wt_bc, wt_s0);

                for (uint32_t k = 0; k < top_k; ++k) {
                    const uint32_t cur_in = bf_in[step & 1u];
                    const uint32_t nxt_in = bf_in[(step + 1u) & 1u];
                    const bool has_nxt = (k + 1u < top_k) || (lm + 1u < m_len[c]);
                    const uint32_t nxt_p =
                        (k + 1u < top_k) ? route.scatter_pos[m * top_k + (k + 1u)]
                                         : (lm + 1u < m_len[c] ? route.scatter_pos[(m + 1u) * top_k] : 0u);

                    st.parallel_begin();
                    if (has_prev_out) {
                        store_row(prev_m, bf_out[prev_out_slot]);
                        has_prev_out = false;
                    }
                    if (has_nxt) {
                        load_row(nxt_p, nxt_in);
                    }
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_addr, cur_in);
                    ArDesc mul;
                    mul.tsk_eu_typ = ArEuType::Mul;
                    mul.tsk_opd_num = 2;
                    mul.opt_res0_prec = TiuPrec::Fp32;
                    mul.opt_opd0_prec = TiuPrec::Fp32;
                    mul.opt_opd1_prec = TiuPrec::Fp32;
                    mul.short_res0_str = ShortStride::AlignEu;
                    mul.short_opd0_str = ShortStride::AlignEu;
                    mul.short_opd1_str = ShortStride::UserStride;
                    mul.opd1_n_str = 0;
                    mul.opd1_c_str = wt_c_str;
                    mul.opd1_h_str = 0;
                    mul.opd1_w_str = 0;
                    mul.res0_n = 1;
                    mul.res0_c = static_cast<uint16_t>(kNpuNum);
                    mul.res0_h = 1;
                    mul.res0_w = static_cast<uint16_t>(w_lane);
                    mul.res0_addr = (k == 0u) ? acc_addr : f_addr;
                    mul.opd0_addr = f_addr;
                    mul.opd1_addr = wt_bc + k * 4u;
                    st.emit_ar(mul);
                    if (k > 0u) {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane,
                                    acc_addr, acc_addr, f_addr);
                    }
                    if (k + 1u == top_k) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane,
                                     bf_out[cur_out_slot], acc_addr);
                        has_prev_out = true;
                        prev_m = m;
                        prev_out_slot = cur_out_slot;
                    }
                    st.parallel_end();
                    step++;
                }
            }
            if (has_prev_out) {
                store_row(prev_m, bf_out[prev_out_slot]);
            }
        });
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(msg++);
    }
    return peak_lmem;
}

} // namespace cv84x6
