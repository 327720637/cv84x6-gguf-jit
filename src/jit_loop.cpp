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

    // Tile up to 16 (m, h) rows in parallel across 16 NPU lanes
    uint32_t max_tr = std::min<uint32_t>(kNpuNum, std::max<uint32_t>(1u, total_rows));
    auto calc_lmem = [&](uint32_t tr) {
        uint32_t sz = 0;
        sz += align64(lmem_tensor_bytes(tr, D, TiuPrec::Bf16)); // bf_buf
        sz += align64(lmem_tensor_bytes(tr, D, TiuPrec::Fp32)); // x_f
        sz += align64(lmem_tensor_bytes(tr, D, TiuPrec::Fp32)); // tmp_f (sq or scale)
        sz += align64(lmem_tensor_bytes(tr, 1u, TiuPrec::Fp32)); // red_f
        sz += align64(lmem_tensor_bytes(tr, 1u, TiuPrec::Fp32)); // tau_f
        return sz;
    };
    while (max_tr > 1u && calc_lmem(max_tr) > kLaneSize) {
        max_tr = std::max<uint32_t>(1u, max_tr / 2u);
    }
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_addr = alloc(lmem_tensor_bytes(max_tr, D, TiuPrec::Bf16));
    const uint32_t x_addr = alloc(lmem_tensor_bytes(max_tr, D, TiuPrec::Fp32));
    const uint32_t tmp_addr = alloc(lmem_tensor_bytes(max_tr, D, TiuPrec::Fp32));
    const uint32_t red_addr = alloc(lmem_tensor_bytes(max_tr, 1u, TiuPrec::Fp32));
    const uint32_t tau_addr = alloc(lmem_tensor_bytes(max_tr, 1u, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("L2Clip LMEM overflow");
    }

    const float thresh_sq = cfg.threshold * cfg.threshold;
    const float inv_d = 1.0f / static_cast<float>(D);

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (r_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        uint32_t r_cur = r_start[c];
        const uint32_t r_end = r_start[c] + r_len[c];
        while (r_cur < r_end) {
            // Keep all rows in a tile within the same token m so scale [h..h+tr) is contiguous
            // AND tau[m] is a single scalar for the tile!
            const uint32_t m = r_cur / H;
            const uint32_t h0 = r_cur % H;
            const uint32_t tr = std::min({max_tr, r_end - r_cur, H - h0});
            const uint64_t row_off = static_cast<uint64_t>(r_cur) * D * 2ULL;

            st.emit_dma_tensor(make_s2l_2d(tr, D, D, DmaFormat::Bf16,
                                           cfg.tag_act, cfg.offset_in + row_off, bf_addr));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, D, x_addr, bf_addr);

            if (cfg.has_scale) {
                const uint64_t sc_off = static_cast<uint64_t>(h0) * D * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(tr, D, D, DmaFormat::Fp32,
                                               cfg.tag_aux, cfg.offset_scale + sc_off, tmp_addr));
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tr, D, x_addr, x_addr, tmp_addr);
            }

            // sum_sq = sum_d x^2
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tr, D, tmp_addr, x_addr, x_addr);
            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tr, D, red_addr, tmp_addr);

            if (cfg.is_rms_norm) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tr, 1u, red_addr, red_addr, f32_bits(inv_d));
                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tr, 1u, red_addr, red_addr, f32_bits(cfg.rms_eps));
                emit_rsqrt_pos_fp32(st, tr, 1u, red_addr, red_addr);
            } else {
                // factor = threshold * rsqrt(max(sum_sq, threshold^2))
                emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tr, 1u, red_addr, red_addr, f32_bits(thresh_sq));
                emit_rsqrt_pos_fp32(st, tr, 1u, red_addr, red_addr);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tr, 1u, red_addr, red_addr, f32_bits(cfg.threshold));
            }

            if (cfg.has_tau) {
                // Load scalar tau[m] into lane 0, broadcast across lanes, fold into red_addr
                st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_dyn, cfg.offset_tau + static_cast<uint64_t>(m) * 4ULL,
                                               tau_addr));
                if (tr > 1u) {
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, tau_addr, tau_addr);
                }
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tr, 1u, red_addr, red_addr, tau_addr);
            }

            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tr, D, x_addr, x_addr, red_addr);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tr, D, bf_addr, x_addr);
            st.emit_dma_tensor(make_l2s_2d(tr, D, D, DmaFormat::Bf16,
                                           bf_addr, cfg.tag_act, cfg.offset_out + row_off));
            r_cur += tr;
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
    // Stream over s in [0..S) so LMEM stays O(Q + 3) * H independent of S!
    uint32_t max_tm = std::min<uint32_t>(kNpuNum, M);
    const uint32_t S_eu = align_up(S, prec_eu_elems(TiuPrec::Fp32));
    auto calc_lmem = [&](uint32_t tm) {
        uint32_t sz = 0;
        sz += align64(lmem_tensor_bytes(tm, H, TiuPrec::Bf16));      // s_bf
        sz += align64(lmem_tensor_bytes(tm, H, TiuPrec::Fp32));      // s_f (normalized state)
        sz += align64(lmem_tensor_bytes(tm, H, TiuPrec::Fp32));      // tmp_f (prod / sq)
        sz += align64(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32)); // q_bc (1 query broadcast across 16 lanes)
        sz += align64(Q * lmem_tensor_bytes(tm, H, TiuPrec::Fp32));  // out_f[Q]
        sz += align64(Q * lmem_tensor_bytes(tm, S, TiuPrec::Fp32));  // scores[Q][tm, S]
        sz += align64(lmem_tensor_bytes(tm, S, TiuPrec::Fp32));      // p_f
        sz += align64(3u * lmem_tensor_bytes(tm, S, TiuPrec::Fp32)); // exp_t0..2
        sz += align64(2u * lmem_tensor_bytes(tm, 1u, TiuPrec::Fp32));// col0, col1
        return sz;
    };
    while (max_tm > 1u && calc_lmem(max_tm) > kLaneSize) {
        max_tm = std::max<uint32_t>(1u, max_tm / 2u);
    }
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t s_bf_addr = alloc(lmem_tensor_bytes(max_tm, H, TiuPrec::Bf16));
    const uint32_t s_f_addr = alloc(lmem_tensor_bytes(max_tm, H, TiuPrec::Fp32));
    const uint32_t tmp_f_addr = alloc(lmem_tensor_bytes(max_tm, H, TiuPrec::Fp32));
    const uint32_t q_bc_addr = alloc(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32));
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

        for (uint32_t lm = 0; lm < m_len[c]; lm += max_tm) {
            const uint32_t tm = std::min(max_tm, m_len[c] - lm);
            const uint32_t m_abs = m_start[c] + lm;

            auto load_norm_state = [&](uint32_t s, bool allow_save) {
                const uint64_t off = cfg.state_offsets[s] + static_cast<uint64_t>(m_abs) * H * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, H, H, DmaFormat::Bf16, cfg.tag_act, off, s_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, s_f_addr, s_bf_addr);
                if (!cfg.state_is_normed[s]) {
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f_addr, s_f_addr, s_f_addr);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, H, col0, tmp_f_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, col0, col0, f32_bits(inv_h));
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, col0, col0, f32_bits(cfg.rms_eps));
                    emit_rsqrt_pos_fp32(st, tm, 1u, col0, col0);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, s_f_addr, s_f_addr, col0);
                    if (allow_save && static_cast<int32_t>(s) == cfg.save_norm_state_idx) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, s_bf_addr, s_f_addr);
                        const uint64_t soff = cfg.save_norm_out_offset + static_cast<uint64_t>(m_abs) * H * 2ULL;
                        st.emit_dma_tensor(make_l2s_2d(tm, H, H, DmaFormat::Bf16, s_bf_addr, cfg.tag_act, soff));
                    }
                }
            };

            // Pass 1: compute scores[q][tm, s] = dot(norm(state[s]), query[q]) * sc
            for (uint32_t s = 0; s < S; ++s) {
                load_norm_state(s, /*allow_save=*/true);
                for (uint32_t q = 0; q < Q; ++q) {
                    const uint64_t qoff = cfg.offset_query + static_cast<uint64_t>(q) * H * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_aux, qoff, q_bc_addr));
                    if (tm > 1u) {
                        emit_lane_bcast(st, TiuPrec::Fp32, H, q_bc_addr, q_bc_addr);
                    }
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f_addr, s_f_addr, q_bc_addr);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, H, col0, tmp_f_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, col0, col0, f32_bits(sc));

                    // Store scalar col0 into scores[q][tm, s] at column offset s * 4 bytes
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
            for (uint32_t s = 0; s < S; ++s) {
                // When S == 1, s_f_addr already holds state[0] from Pass 1!
                if (S > 1u) {
                    load_norm_state(s, /*allow_save=*/false);
                }
                for (uint32_t q = 0; q < Q; ++q) {
                    const uint32_t sc_q = sc_base + q * sc_stride;
                    const uint32_t out_q = out_f_base + q * out_f_stride;
                    // Extract prob[q, s] into col0 [tm, 1]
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
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, out_q, s_f_addr, col0);
                    } else {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f_addr, s_f_addr, col0);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, H, out_q, out_q, tmp_f_addr);
                    }
                }
            }

            // Store outputs out[q] BF16
            for (uint32_t q = 0; q < Q; ++q) {
                const uint32_t out_q = out_f_base + q * out_f_stride;
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, s_bf_addr, out_q);
                const uint64_t ooff = cfg.out_offsets[q] + static_cast<uint64_t>(m_abs) * H * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(tm, H, H, DmaFormat::Bf16, s_bf_addr, cfg.tag_act, ooff));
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
    auto calc = [&](uint32_t tb) {
        return align64(tb * row_bf16_b) + 7u * align64(tb * row_f32_b);
    };
    while (t_blk > 1u && calc(t_blk) > kLaneSize) {
        t_blk = std::max<uint32_t>(1u, t_blk / 2u);
    }
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_addr = alloc(t_blk * row_bf16_b);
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

            // f_a = tanh(forget_pre)
            st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          cfg.tag_act, cfg.offset_forget_pre + boff, bf_addr));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_a, bf_addr, tb);
            emit_lmem_fp32_tanh(st, tb * kNpuNum, w_lane, f_a, f_a, t0, t1, t2, t3);
            // f_b = cur; f_out = cur - forget * cur
            st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          cfg.tag_act, cfg.offset_cur + boff, bf_addr));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_b, bf_addr, tb);
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_a, f_b, tb);
            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, kNpuNum, w_lane, f_out, f_b, f_a, tb);

            // f_a = tanh(gain_pre)
            st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          cfg.tag_act, cfg.offset_gain_pre + boff, bf_addr));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_a, bf_addr, tb);
            emit_lmem_fp32_tanh(st, tb * kNpuNum, w_lane, f_a, f_a, t0, t1, t2, t3);
            // f_b = msg; f_out += gain * msg
            st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          cfg.tag_act, cfg.offset_msg + boff, bf_addr));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_b, bf_addr, tb);
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_a, f_b, tb);
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, f_out, f_out, f_a, tb);

            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf_addr, f_out, tb);
            st.emit_dma_tensor(make_l2s_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          bf_addr, cfg.tag_act, cfg.offset_out + boff));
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

    // When has_dynamic: each core owns n_dyn_heads / num_cores complete heads; each head occupies
    // head_ch = C / n_dyn_heads contiguous channels. In our 16-lane layout [16, w_lane], channel
    // (lane * w_lane + j) belongs to head ((lane * w_lane + j) / head_ch).
    // Even cleaner: when has_dynamic, map each head to all 16 lanes sequentially!
    // (C_core = heads_per_core * head_ch, head_w = head_ch / 16 -> each head is [16, head_w],
    //  so all 16 lanes of a head share the SAME dynamic tap scalar!)
    const uint32_t heads_per_core = cfg.has_dynamic ? (cfg.n_dyn_heads / num_cores) : 1u;
    const uint32_t seg_ch = C_core / heads_per_core;
    const uint32_t seg_w_lane = seg_ch / kNpuNum;
    const uint32_t seg_w_eu_f32 = align_up(seg_w_lane, prec_eu_elems(TiuPrec::Fp32));
    const uint32_t seg_row_f32_b = seg_w_eu_f32 * 4u;
    const uint32_t seg_row_bf16_b = align_up(seg_w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;

    uint32_t t_blk = std::min<uint32_t>(cfg.n_seq_tokens, 64u);
    auto calc_lmem = [&](uint32_t tb) {
        uint32_t sz = 0;
        sz += align64(K * seg_row_f32_b);              // conv_w [K, 16, seg_w_lane]
        sz += align64((d_conv + tb) * seg_row_f32_b);  // x_win [d_conv + tb, 16, seg_w_lane]
        sz += align64(tb * seg_row_bf16_b);            // bf_tmp
        sz += align64(tb * seg_row_f32_b);             // acc
        sz += align64(tb * seg_row_f32_b);             // f_tmp
        if (cfg.has_dynamic) {
            sz += align64(lmem_tensor_bytes(1u, K, TiuPrec::Bf16));      // dyn_bf [1, K]
            sz += align64(lmem_tensor_bytes(kNpuNum, K, TiuPrec::Fp32)); // dyn_f_bc [16, K]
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
    const uint32_t dyn_bf = cfg.has_dynamic ? alloc(lmem_tensor_bytes(1u, K, TiuPrec::Bf16)) : 0u;
    const uint32_t dyn_f_bc = cfg.has_dynamic ? alloc(lmem_tensor_bytes(kNpuNum, K, TiuPrec::Fp32)) : 0u;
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

                    // Dynamic input-dependent per-head taps:
                    //   acc[t] += sum_{lag=0}^{K-1} x_win[t + (K - 1 - lag)] * dyn[t, head_abs, lag]
                    if (cfg.has_dynamic) {
                        for (uint32_t ti = 0; ti < tb; ++ti) {
                            const uint64_t doff = cfg.offset_dynamic +
                                (static_cast<uint64_t>(m_abs + ti) * dyn_stride +
                                 static_cast<uint64_t>(head_abs) * K) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(1u, K, K, DmaFormat::Bf16,
                                                           cfg.tag_act, doff, dyn_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, K, dyn_f_bc, dyn_bf);
                            emit_lane_bcast(st, TiuPrec::Fp32, K, dyn_f_bc, dyn_f_bc);

                            const uint32_t acc_t = acc_lmem + ti * seg_row_f32_b;
                            const uint32_t tmp_t = f_tmp + ti * seg_row_f32_b;
                            for (uint32_t lag = 0; lag < K; ++lag) {
                                const uint32_t src_t = x_win + (ti + (K - 1u - lag)) * seg_row_f32_b;
                                // Broadcast dyn_f_bc[:, lag] across w = seg_w_lane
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
                                mul.opd1_c_str = align_up(K, prec_eu_elems(TiuPrec::Fp32));
                                mul.opd1_h_str = 0;
                                mul.opd1_w_str = 0;
                                mul.res0_n = 1;
                                mul.res0_c = static_cast<uint16_t>(kNpuNum);
                                mul.res0_h = 1;
                                mul.res0_w = static_cast<uint16_t>(seg_w_lane);
                                mul.res0_addr = tmp_t;
                                mul.opd0_addr = src_t;
                                mul.opd1_addr = dyn_f_bc + lag * 4u;
                                st.emit_ar(mul);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, seg_w_lane,
                                            acc_t, acc_t, tmp_t, 1u);
                            }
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
    const uint32_t B_q = std::min<uint32_t>(kNpuNum, n_tps);
    const uint32_t num_kv_blocks = kv_bucket / B_kv;
    const uint32_t B_rb = 256u;
    const bool use_rel_tbl_hoist =
        (cfg.offset_rel_tbl_scratch != UINT64_MAX) &&
        (cfg.rel_tbl_core_stride_b >= static_cast<uint64_t>(B_q) * cfg.rel_bins * 4ULL) &&
        (num_kv_blocks >= 2u) &&
        (cfg.rel_bins <= 2048u);

    // LMEM layout (~24 KiB/lane for D=128, B_q=16, B_kv=64, R=16)
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t q_bf_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t k_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t v_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t r_bf_addr = alloc(lmem_tensor_bytes(B_q, R, TiuPrec::Bf16));
    const uint32_t r_f32_addr = use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(B_q, R, TiuPrec::Fp32));
    const uint32_t sink_bf_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Bf16));
    const uint32_t sink_f32_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t rel_bias_tbl_bf_addr =
        use_rel_tbl_hoist ? alloc(lmem_tensor_bytes(cfg.rel_bins, R, TiuPrec::Bf16)) : 0u;
    const uint32_t rel_tbl_blk_f32_addr =
        use_rel_tbl_hoist ? alloc(lmem_tensor_bytes(B_q, std::min(B_rb, cfg.rel_bins), TiuPrec::Fp32)) : 0u;
    const uint32_t rb_bf_addr[2] = {
        use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(B_q, B_kv * R, TiuPrec::Bf16)),
        use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(B_q, B_kv * R, TiuPrec::Bf16)),
    };
    const uint32_t rb_f32_addr = use_rel_tbl_hoist ? 0u : alloc(lmem_tensor_bytes(B_q, B_kv * R, TiuPrec::Fp32));
    const uint32_t rb_s_addr[2] = {
        alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32)),
        use_rel_tbl_hoist ? alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32)) : 0u,
    };
    const uint32_t mask_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t s_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t s_bf_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Bf16));
    const uint32_t o_acc_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t pv_f32_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t gate_f32_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t exp_t0 = alloc(lmem_tensor_bytes(B_q, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t exp_t1 = alloc(lmem_tensor_bytes(B_q, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t exp_t2 = alloc(lmem_tensor_bytes(B_q, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t exp_t3 = alloc(lmem_tensor_bytes(B_q, std::max(B_kv, D), TiuPrec::Fp32));
    const uint32_t m_prev_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t m_new_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t m_blk_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t l_prev_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t l_blk_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t alpha_addr = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t col_t0 = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t col_t1 = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
    const uint32_t col_t2 = alloc(lmem_tensor_bytes(B_q, 1u, TiuPrec::Fp32));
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
                            uint32_t tm = std::min(B_q, run.tok_len - off);
                            if (cfg.kv_stream_stride_b > 0ULL) {
                                tm = std::min<uint32_t>(tm, cfg.max_seq - static_cast<uint32_t>(loc));
                            }
                            const uint32_t m_abs = run.tok_start + off;
                            const uint64_t src_off = (static_cast<uint64_t>(m_abs) * kv_dim + kh * D) * 2ULL;
                            const uint64_t dst_off =
                                strm * cfg.kv_stream_stride_b + head_kv_off + loc * D * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_k + src_off, q_bf_addr));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_addr, cfg.tag_kv_k_write,
                                                           cfg.offset_kv_k + dst_off));
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_v + src_off, q_bf_addr));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_addr, cfg.tag_kv_v_write,
                                                           cfg.offset_kv_v + dst_off));
                            off += tm;
                        }
                    }
                } else {
                    const uint32_t n_w_groups = cfg.per_token_kv_write ? n_streams : 1u;
                    const uint32_t group_toks = M / n_w_groups;
                    for (uint32_t s = 0; s < n_w_groups; ++s) {
                        const uint8_t kw_tag = cfg.per_token_kv_write ? cfg.kv_write_k_tags[s] : cfg.tag_kv_k_write;
                        const uint8_t vw_tag = cfg.per_token_kv_write ? cfg.kv_write_v_tags[s] : cfg.tag_kv_v_write;
                        const uint64_t sub256 = cfg.per_token_kv_write ? cfg.kv_write_sub256_offs[s] : cfg.kv_write_sub256_offs[0];
                        for (uint32_t off = 0; off < group_toks; off += B_q) {
                            const uint32_t tm = std::min(B_q, group_toks - off);
                            const uint32_t m_abs = s * group_toks + off;
                            const uint64_t src_off = (static_cast<uint64_t>(m_abs) * kv_dim + kh * D) * 2ULL;
                            const uint64_t dst_off = head_kv_off + sub256 + static_cast<uint64_t>(off) * D * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_k + src_off, q_bf_addr));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_addr, kw_tag, cfg.offset_kv_k + dst_off));
                            st.emit_dma_tensor(make_s2l_2d(tm, D, kv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_v + src_off, q_bf_addr));
                            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                           q_bf_addr, vw_tag, cfg.offset_kv_v + dst_off));
                        }
                    }
                }
            }
        }
        if (!local_kv_ownership && num_cores > 1u) {
            cmd_buf.emit_all_cores_barrier(cfg.kv_ready_msg_id);
        }
    }

    // Phase B: Double-Buffered Online FlashAttention + Indexed Relative Bias + Zero Sink + Output Gate
    const uint32_t rb_row_b = align_up(R, prec_eu_elems(TiuPrec::Bf16)) * 2u;
    run_for_cores(num_cores, /*parallel=*/(M >= 32u), [&](uint32_t c) {
        auto& st = cmd_buf.core(c);
        if (use_rel_tbl_hoist && !core_q_heads[c].empty()) {
            st.emit_dma_tensor(make_s2l_2d(cfg.rel_bins, R, R, DmaFormat::Bf16,
                                           cfg.tag_aux, cfg.offset_rel_bias_bf16, rel_bias_tbl_bf_addr));
        }
        const uint64_t core_rel_tbl_off =
            use_rel_tbl_hoist ? (cfg.offset_rel_tbl_scratch + static_cast<uint64_t>(c) * cfg.rel_tbl_core_stride_b)
                              : 0ULL;

        for (uint32_t s = 0; s < n_streams; ++s) {
            const uint8_t kr_tag = cfg.per_stream_kv_read ? cfg.kv_read_k_tags[s] : cfg.tag_kv_k_read;
            const uint8_t vr_tag = cfg.per_stream_kv_read ? cfg.kv_read_v_tags[s] : cfg.tag_kv_v_read;
            const uint32_t stream_tok_base = s * n_tps;
            const uint64_t stream_kv_base =
                cfg.kv_read_base_off + static_cast<uint64_t>(s) * cfg.kv_read_stream_stride_b;

            for (uint32_t qh : core_q_heads[c]) {
                const uint32_t kh = qh / gqa_ratio;
                const uint64_t head_kv_off = stream_kv_base + static_cast<uint64_t>(kh) * kv_head_stride_b;

                for (uint32_t q_off = 0; q_off < n_tps; q_off += B_q) {
                    const uint32_t cur_bq = std::min(B_q, n_tps - q_off);
                    const uint32_t m_abs = stream_tok_base + q_off;

                    // Load Q[m_abs..+cur_bq, qh, D], R[m_abs..+cur_bq, qh, R], sink_proj[m_abs..+cur_bq, qh]
                    const uint32_t sk_stride = (cfg.sink_proj_stride > 0) ? cfg.sink_proj_stride : Hq;
                    const uint64_t q_in_off = (static_cast<uint64_t>(m_abs) * q_dim + qh * D) * 2ULL;
                    const uint64_t r_in_off = (static_cast<uint64_t>(m_abs) * r_dim + qh * R) * 2ULL;
                    const uint64_t sk_in_off = (static_cast<uint64_t>(m_abs) * sk_stride + qh) * 2ULL;

                    st.emit_dma_tensor(make_s2l_2d(cur_bq, D, q_dim, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_q + q_in_off, q_bf_addr));
                    st.emit_dma_tensor(make_s2l_2d(cur_bq, R, r_dim, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_r + r_in_off, r_bf_addr));
                    st.emit_dma_tensor(make_s2l_2d(cur_bq, 1u, sk_stride, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_sink_proj + sk_in_off, sink_bf_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, 1u, sink_f32_addr, sink_bf_addr);

                    if (use_rel_tbl_hoist) {
                        // Precompute S_rel[cur_bq, rel_bins] = R @ rel_bias^T - sink_proj once per (qh, q_tile)
                        for (uint32_t rb0 = 0; rb0 < cfg.rel_bins; rb0 += B_rb) {
                            const uint32_t tb = std::min(B_rb, cfg.rel_bins - rb0);
                            const uint32_t tbl_sub = rel_bias_tbl_bf_addr + (rb0 / kNpuNum) * rb_row_b;
                            st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, tb, tb, R,
                                                 r_bf_addr, tbl_sub, rel_tbl_blk_f32_addr, TiuPrec::Fp32));
                            emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, tb,
                                            rel_tbl_blk_f32_addr, rel_tbl_blk_f32_addr, sink_f32_addr);
                            st.emit_dma_tensor(make_l2s_2d(cur_bq, tb, cfg.rel_bins, DmaFormat::Fp32,
                                                           rel_tbl_blk_f32_addr, cfg.tag_act,
                                                           core_rel_tbl_off + static_cast<uint64_t>(rb0) * 4ULL));
                        }
                    } else {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, R, r_f32_addr, r_bf_addr);
                    }

                    auto load_kv_rb_blk = [&](uint32_t blk) {
                        const uint32_t slot = blk & 1u;
                        const uint64_t kv_blk_off = head_kv_off + static_cast<uint64_t>(blk) * B_kv * D * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                       kr_tag, cfg.offset_kv_k + kv_blk_off, k_blk_bf[slot]));
                        st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                       vr_tag, cfg.offset_kv_v + kv_blk_off, v_blk_bf[slot]));

                        const uint64_t idx_off = cfg.offset_bias_idxs +
                            (static_cast<uint64_t>(m_abs) * kv_bucket + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                        if (use_rel_tbl_hoist) {
                            // Gather scalar precomputed bias [cur_bq, B_kv] FP32 directly into rb_s_addr[slot]
                            DmaGatherDesc gd;
                            gd.stride_enable = 1;
                            gd.src_data_format = DmaFormat::Fp32;
                            gd.src_csize = cur_bq;
                            gd.src_hsize = cfg.rel_bins;
                            gd.src_wsize = 1;
                            gd.src_cstride = cfg.rel_bins;
                            gd.src_hstride = 1;
                            gd.dst_csize = cur_bq;
                            gd.dst_hsize = B_kv;
                            gd.dst_wsize = 1;
                            gd.dst_cstride = B_kv;
                            gd.dst_hstride = 1;
                            gd.index_csize = cur_bq;
                            gd.index_hsize = B_kv;
                            gd.index_cstride = kv_bucket;
                            gd.src_addr = make_tagged_addr(cfg.tag_act, core_rel_tbl_off);
                            gd.dst_addr = make_lmem_dma_addr(rb_s_addr[slot]);
                            gd.index_addr = make_tagged_addr(cfg.tag_dyn, idx_off);
                            st.emit_dma_gather(gd);
                        } else {
                            // Gather rel_bias_bf16[bias_idxs[m_abs..+cur_bq, blk*B_kv..+B_kv], 0..R-1] -> rb_bf_addr[slot]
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
                        }
                    };

                    load_kv_rb_blk(0u);

                    for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
                        const uint32_t slot = blk & 1u;
                        const uint64_t mask_off =
                            (static_cast<uint64_t>(m_abs) * kv_bucket + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(cur_bq, B_kv, kv_bucket, DmaFormat::Fp32,
                                                       cfg.tag_dyn, cfg.offset_attn_mask + mask_off, mask_f32_addr));

                        st.parallel_begin();
                        if (blk + 1u < num_kv_blocks) {
                            load_kv_rb_blk(blk + 1u);
                        }

                        // S = (Q @ K^T) * attn_scale + mask
                        st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, B_kv, B_kv, D,
                                             q_bf_addr, k_blk_bf[slot], s_f32_addr, TiuPrec::Fp32));
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, B_kv,
                                      s_f32_addr, s_f32_addr, f32_bits(attn_scale));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                    s_f32_addr, s_f32_addr, mask_f32_addr);

                        if (use_rel_tbl_hoist) {
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                        s_f32_addr, s_f32_addr, rb_s_addr[slot]);
                        } else {
                            // Relative bias: dot(R[cur_bq, R], rb_bf[cur_bq, B_kv, R]) - sink_proj[cur_bq, 1]
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, B_kv * R,
                                         rb_f32_addr, rb_bf_addr[slot]);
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
                                mul.res0_c = static_cast<uint16_t>(cur_bq);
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
                            // Sum over R along inner stride: rb_s[q, b] = sum_{r=0}^{R-1} rb_f32[q, b, r]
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
                                    cp.res0_c = static_cast<uint16_t>(cur_bq);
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
                                    add.res0_c = static_cast<uint16_t>(cur_bq);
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
                            emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                            rb_s_addr[0], rb_s_addr[0], sink_f32_addr);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                        s_f32_addr, s_f32_addr, rb_s_addr[0]);
                        }

                        // Online FlashAttention update
                        const uint32_t prev_max = (blk & 1u) ? m_new_addr : m_prev_addr;
                        const uint32_t next_max = (blk & 1u) ? m_prev_addr : m_new_addr;
                        const uint32_t block_max = (blk > 0u) ? m_blk_addr : next_max;
                        emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, B_kv, block_max, s_f32_addr);

                        if (blk == 0u) {
                            emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                            s_f32_addr, s_f32_addr, block_max);
                            emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, p_f32_addr, exp_t0, exp_t1, exp_t2);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv, l_prev_addr, p_f32_addr);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, p_f32_addr);
                            st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, B_kv,
                                                 s_bf_addr, v_blk_bf[slot], o_acc_addr, TiuPrec::Fp32));
                        } else {
                            emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1u, next_max, prev_max, m_blk_addr);
                            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1u, alpha_addr, prev_max, next_max);
                            emit_lmem_fp32_exp(st, cur_bq, 1u, alpha_addr, alpha_addr, col_t0, col_t1, col_t2);
                            emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                            s_f32_addr, s_f32_addr, next_max);
                            emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, p_f32_addr, exp_t0, exp_t1, exp_t2);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv, l_blk_addr, p_f32_addr);
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1u, l_prev_addr, l_prev_addr, alpha_addr);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1u, l_prev_addr, l_prev_addr, l_blk_addr);
                            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D, o_acc_addr, o_acc_addr, alpha_addr);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, p_f32_addr);
                            st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, B_kv,
                                                 s_bf_addr, v_blk_bf[slot], pv_f32_addr, TiuPrec::Fp32));
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D, o_acc_addr, o_acc_addr, pv_f32_addr);
                        }
                        st.parallel_end();
                    }

                    // Fold zero sink (logit s = 0.0f) into (final_max, l_prev_addr, o_acc_addr)
                    if (cfg.has_zero_sink) {
                        const uint32_t final_max = (num_kv_blocks & 1u) ? m_new_addr : m_prev_addr;
                        // m_blk = max(final_max, 0.0f)
                        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1u,
                                      m_blk_addr, final_max, f32_bits(0.0f));
                        // alpha = exp(final_max - m_blk)
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1u,
                                    alpha_addr, final_max, m_blk_addr);
                        emit_lmem_fp32_exp(st, cur_bq, 1u, alpha_addr, alpha_addr, col_t0, col_t1, col_t2);
                        // l_blk = exp(0.0f - m_blk) = exp(-m_blk)
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1u,
                                      l_blk_addr, m_blk_addr, f32_bits(-1.0f));
                        emit_lmem_fp32_exp(st, cur_bq, 1u, l_blk_addr, l_blk_addr, col_t0, col_t1, col_t2);
                        // o_acc *= alpha; l_prev = l_prev * alpha + l_blk
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                        o_acc_addr, o_acc_addr, alpha_addr);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1u,
                                    l_prev_addr, l_prev_addr, alpha_addr);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1u,
                                    l_prev_addr, l_prev_addr, l_blk_addr);
                    }

                    // Normalize O /= L
                    emit_rcp_pos_fp32(st, cur_bq, 1u, alpha_addr, l_prev_addr);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                    o_acc_addr, o_acc_addr, alpha_addr);

                    // Optional fused output gate: O *= sigmoid(attn_gate)
                    if (cfg.has_output_gate) {
                        st.emit_dma_tensor(make_s2l_2d(cur_bq, D, q_dim, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_attn_gate + q_in_off, q_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, gate_f32_addr, q_bf_addr);
                        emit_lmem_fp32_sigmoid(st, cur_bq, D, gate_f32_addr, pv_f32_addr,
                                               exp_t0, exp_t1, exp_t2, exp_t3);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                    o_acc_addr, o_acc_addr, pv_f32_addr);
                    }

                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, q_bf_addr, o_acc_addr);
                    st.emit_dma_tensor(make_l2s_2d(cur_bq, D, q_dim, DmaFormat::Bf16,
                                                   q_bf_addr, cfg.tag_act, cfg.offset_out + q_in_off));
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
                   align64(u8q_sz) + align64(dq_sz) + 8u * align64(v_f) + align64(v_bf);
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
        const uint32_t out_bf = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16));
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
            };

            auto store_out = [&](const P1Job& jb) {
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
                sd.src_addr = make_lmem_dma_addr(out_bf);
                sd.dst_addr = make_tagged_addr(
                    cfg.tag_act, cfg.offset_moe_act + (static_cast<uint64_t>(jb.s) * N_exp + jb.n_abs) * 2ULL);
                st.emit_dma_tensor(sd);
            };

            if (use_db && !jobs.empty()) {
                load_half(jobs[0], /*is_up=*/false, 0u);
                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    st.parallel_begin();
                    load_half(jb, /*is_up=*/true, 1u);
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, H, dq_addr, x_lmem, gate_f, TiuPrec::Fp32));
                    st.parallel_end();

                    st.parallel_begin();
                    if (ji + 1u < jobs.size()) {
                        load_half(jobs[ji + 1u], /*is_up=*/false, 0u);
                    }
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, gs, cfg.gate_up_bits, false,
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
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, out_bf, out_f);
                    st.parallel_end();

                    store_out(jb);
                }
            } else {
                for (const auto& jb : jobs) {
                    load_half(jb, /*is_up=*/false, 0u);
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, gs, cfg.gate_up_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.gate_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, H, dq_addr, x_lmem, gate_f, TiuPrec::Fp32));

                    load_half(jb, /*is_up=*/true, 0u);
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, gs, cfg.gate_up_bits, false,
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
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, out_bf, out_f);
                    store_out(jb);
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
                   align64(lmem_tensor_bytes(tn, 1u, TiuPrec::Bf16)) +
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
        const uint32_t out_bf = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16));
        const uint32_t part_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t acc_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t ws_bc_base = alloc(ws_all_sz);
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("SituMoe Phase 2 LMEM overflow");
        }

        const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
        struct P2Job { uint32_t h_abs, tn, s; bool is_first_s, is_last_s; };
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
            while (lh < h_len[c]) {
                const uint32_t h_abs = h_start[c] + lh;
                const uint32_t ln_in = h_abs % sl.slice_n;
                const uint32_t tn = std::min({tn_cap, h_len[c] - lh, sl.slice_n - ln_in});
                for (uint32_t s = 0; s < K_slots; ++s) {
                    jobs.push_back({h_abs, tn, s, s == 0u, s + 1u == K_slots});
                }
                lh += tn;
            }

            auto load_down = [&](const P2Job& jb, uint32_t buf) {
                const uint32_t s_id = jb.h_abs / sl.slice_n;
                const uint32_t ln_in = jb.h_abs % sl.slice_n;
                const uint32_t cur_idx = idx_lmem + jb.s * kEuBytes;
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

            auto store_h = [&](const P2Job& jb) {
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
                sd.src_addr = make_lmem_dma_addr(out_bf);
                sd.dst_addr = make_tagged_addr(cfg.tag_act, cfg.offset_out + static_cast<uint64_t>(jb.h_abs) * 2ULL);
                st.emit_dma_tensor(sd);
            };

            if (use_db && !jobs.empty()) {
                load_down(jobs[0], 0u);
                for (size_t ji = 0; ji < jobs.size(); ++ji) {
                    const auto& jb = jobs[ji];
                    const uint32_t cur_b = static_cast<uint32_t>(ji & 1u);
                    const uint32_t nxt_b = cur_b ^ 1u;
                    const uint32_t act_cur = act_base + jb.s * act_row_sz;
                    const uint32_t ws_bc = ws_bc_base + jb.s * ws_one_sz;

                    st.parallel_begin();
                    if (ji + 1u < jobs.size()) {
                        load_down(jobs[ji + 1u], nxt_b);
                    }
                    emit_dequant_weight_tile_lmem(st, jb.tn, N_exp, gs, cfg.down_bits, false,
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
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, out_bf, acc_f);
                    }
                    st.parallel_end();

                    if (jb.is_last_s) {
                        store_h(jb);
                    }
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
                    emit_dequant_weight_tile_lmem(st, jb.tn, N_exp, gs, cfg.down_bits, false,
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
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, jb.tn, 1u, out_bf, acc_f);
                        store_h(jb);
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

    // Stage 2: Bucketed gate_up + per-expert FP32 gate_up_scale + SiTU -> packed_act [P, N_exp]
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

        auto calc_s2 = [&](uint32_t tn, uint32_t tm, bool db) {
            const uint32_t wq_set = align64(div_up(tn, kNpuNum) * u8_eu_stride(p0)) +
                                    (p1 ? align64(div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u) +
                                    align64(div_up(tn, kNpuNum) * align_up(ng_h * 4u, kEuBytes));
            const uint32_t dq_region = align64(lmem_tensor_bytes(tn, H, TiuPrec::Int8)) +
                                       align64(lmem_tensor_bytes(tn, H, TiuPrec::Bf16));
            const uint32_t situ_region = 6u * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32));
            return align64(lmem_tensor_bytes(tm, H, TiuPrec::Bf16)) +
                   (db ? 2u : 1u) * wq_set +
                   std::max(dq_region, situ_region) +
                   2u * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32)) +
                   align64(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16));
        };
        uint32_t tn_cap = sliced ? std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_n))
                                 : std::max<uint32_t>(kNpuNum, std::min<uint32_t>(64u, max_core_n));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        uint32_t tm_cap = max_bm;
        while (calc_s2(tn_cap, tm_cap, false) > kLaneSize) {
            if (tn_cap > kNpuNum) tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
            else if (tm_cap > 1u) tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);
            else break;
        }
        const bool use_db = (calc_s2(tn_cap, tm_cap, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_lmem = alloc(lmem_tensor_bytes(tm_cap, H, TiuPrec::Bf16));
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
        const uint32_t out_bf = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16));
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
            for (const auto& bk : route.buckets) {
                const float gu_sc = cfg.gate_up_scale_host ? cfg.gate_up_scale_host[bk.expert_id] : 1.0f;
                for (uint32_t r0 = 0; r0 < bk.count; r0 += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, bk.count - r0);
                    const uint32_t p_abs = bk.row_offset + r0;
                    st.emit_dma_tensor(make_s2l_2d(tm, H, H, DmaFormat::Bf16,
                                                   cfg.tag_act,
                                                   cfg.offset_packed_in + static_cast<uint64_t>(p_abs) * H * 2ULL,
                                                   x_lmem));
                    if (use_db && !n_tiles.empty()) {
                        load_gu_tile(st, bk.expert_id, n_tiles[0].n_abs, n_tiles[0].tn, 0u);
                        for (size_t ti = 0; ti < n_tiles.size(); ++ti) {
                            const uint32_t n_abs = n_tiles[ti].n_abs;
                            const uint32_t tn = n_tiles[ti].tn;
                            st.parallel_begin();
                            load_gu_tile(st, bk.expert_id, N_exp + n_abs, tn, 1u);
                            emit_dequant_weight_tile_lmem(st, tn, H, gs, cfg.gate_up_bits, false,
                                                          w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                          cfg.gate_up_sym_zp);
                            st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, H, x_lmem, dq_addr, gate_f, TiuPrec::Fp32));
                            st.parallel_end();

                            st.parallel_begin();
                            if (ti + 1u < n_tiles.size()) {
                                load_gu_tile(st, bk.expert_id, n_tiles[ti + 1u].n_abs, n_tiles[ti + 1u].tn, 0u);
                            }
                            emit_dequant_weight_tile_lmem(st, tn, H, gs, cfg.gate_up_bits, false,
                                                          w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_addr,
                                                          cfg.gate_up_sym_zp);
                            st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, H, x_lmem, dq_addr, up_f, TiuPrec::Fp32));
                            if (cfg.gate_up_scale_host && gu_sc != 1.0f) {
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tn, gate_f, gate_f, f32_bits(gu_sc));
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tn, up_f, up_f, f32_bits(gu_sc));
                            }
                            emit_lmem_fp32_situ(st, tm, tn, gate_f, up_f, out_f,
                                                cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, out_bf, out_f);
                            st.parallel_end();

                            st.emit_dma_tensor(make_l2s_2d(
                                tm, tn, N_exp, DmaFormat::Bf16, out_bf, cfg.tag_act,
                                cfg.offset_packed_act + (static_cast<uint64_t>(p_abs) * N_exp + n_abs) * 2ULL));
                        }
                    } else {
                        for (const auto& nt : n_tiles) {
                            load_gu_tile(st, bk.expert_id, nt.n_abs, nt.tn, 0u);
                            emit_dequant_weight_tile_lmem(st, nt.tn, H, gs, cfg.gate_up_bits, false,
                                                          w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                          cfg.gate_up_sym_zp);
                            st.emit_mm2(make_mm2(Mm2EuType::NT, tm, nt.tn, nt.tn, H, x_lmem, dq_addr, gate_f, TiuPrec::Fp32));

                            load_gu_tile(st, bk.expert_id, N_exp + nt.n_abs, nt.tn, 0u);
                            emit_dequant_weight_tile_lmem(st, nt.tn, H, gs, cfg.gate_up_bits, false,
                                                          w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                          cfg.gate_up_sym_zp);
                            st.emit_mm2(make_mm2(Mm2EuType::NT, tm, nt.tn, nt.tn, H, x_lmem, dq_addr, up_f, TiuPrec::Fp32));

                            if (cfg.gate_up_scale_host && gu_sc != 1.0f) {
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, nt.tn, gate_f, gate_f, f32_bits(gu_sc));
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, nt.tn, up_f, up_f, f32_bits(gu_sc));
                            }
                            emit_lmem_fp32_situ(st, tm, nt.tn, gate_f, up_f, out_f,
                                                cfg.situ_beta, cfg.situ_linear_beta, t0, t1, t2, t3, t4);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, nt.tn, out_bf, out_f);
                            st.emit_dma_tensor(make_l2s_2d(
                                tm, nt.tn, N_exp, DmaFormat::Bf16, out_bf, cfg.tag_act,
                                cfg.offset_packed_act + (static_cast<uint64_t>(p_abs) * N_exp + nt.n_abs) * 2ULL));
                        }
                    }
                }
            }
        });
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    // Stage 3: Bucketed down_exps -> packed_out [P, H]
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

        auto calc_s3 = [&](uint32_t tn, uint32_t tm, bool db) {
            const uint32_t wq_set = align64(div_up(tn, kNpuNum) * u8_eu_stride(p0)) +
                                    (p1 ? align64(div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u) +
                                    align64(div_up(tn, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
            return align64(lmem_tensor_bytes(tm, N_exp, TiuPrec::Bf16)) +
                   (db ? 2u : 1u) * wq_set +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Int8)) +
                   align64(lmem_tensor_bytes(tn, N_exp, TiuPrec::Bf16)) +
                   (cfg.down_scale_host ? align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32)) : 0u) +
                   align64(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16));
        };
        uint32_t tn_cap = sliced ? std::min<uint32_t>(sl.slice_n, std::max<uint32_t>(kNpuNum, max_core_h))
                                 : std::max<uint32_t>(kNpuNum, std::min<uint32_t>(64u, max_core_h));
        tn_cap = (tn_cap / kNpuNum) * kNpuNum;
        uint32_t tm_cap = max_bm;
        while (calc_s3(tn_cap, tm_cap, false) > kLaneSize) {
            if (tn_cap > kNpuNum) tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
            else if (tm_cap > 1u) tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);
            else break;
        }
        const bool use_db = (calc_s3(tn_cap, tm_cap, true) <= kLaneSize);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t a_lmem = alloc(lmem_tensor_bytes(tm_cap, N_exp, TiuPrec::Bf16));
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
        const uint32_t y_bf = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16));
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
            for (const auto& bk : route.buckets) {
                const float ds_sc = cfg.down_scale_host ? cfg.down_scale_host[bk.expert_id] : 1.0f;
                for (uint32_t r0 = 0; r0 < bk.count; r0 += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, bk.count - r0);
                    const uint32_t p_abs = bk.row_offset + r0;
                    st.emit_dma_tensor(make_s2l_2d(tm, N_exp, N_exp, DmaFormat::Bf16,
                                                   cfg.tag_act,
                                                   cfg.offset_packed_act + static_cast<uint64_t>(p_abs) * N_exp * 2ULL,
                                                   a_lmem));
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
                            emit_dequant_weight_tile_lmem(st, tn, N_exp, gs, cfg.down_bits, false,
                                                          w_addr[cur_b], whi_addr[cur_b], u8q_addr, q_addr[cur_b], dq_addr,
                                                          cfg.down_sym_zp);
                            if (cfg.down_scale_host && ds_sc != 1.0f) {
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, N_exp, a_lmem, dq_addr, y_f, TiuPrec::Fp32));
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tn, y_f, y_f, f32_bits(ds_sc));
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, y_bf, y_f);
                            } else {
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, N_exp, a_lmem, dq_addr, y_bf, TiuPrec::Bf16));
                            }
                            st.parallel_end();

                            st.emit_dma_tensor(make_l2s_2d(
                                tm, tn, H, DmaFormat::Bf16, y_bf, cfg.tag_act,
                                cfg.offset_packed_out + (static_cast<uint64_t>(p_abs) * H + h_abs) * 2ULL));
                        }
                    } else {
                        for (const auto& ht : h_tiles) {
                            load_dn_tile(st, bk.expert_id, ht.h_abs, ht.tn, 0u);
                            emit_dequant_weight_tile_lmem(st, ht.tn, N_exp, gs, cfg.down_bits, false,
                                                          w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                          cfg.down_sym_zp);
                            if (cfg.down_scale_host && ds_sc != 1.0f) {
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, ht.tn, ht.tn, N_exp, a_lmem, dq_addr, y_f, TiuPrec::Fp32));
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, ht.tn, y_f, y_f, f32_bits(ds_sc));
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, ht.tn, y_bf, y_f);
                            } else {
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, ht.tn, ht.tn, N_exp, a_lmem, dq_addr, y_bf, TiuPrec::Bf16));
                            }
                            st.emit_dma_tensor(make_l2s_2d(
                                tm, ht.tn, H, DmaFormat::Bf16, y_bf, cfg.tag_act,
                                cfg.offset_packed_out + (static_cast<uint64_t>(p_abs) * H + ht.h_abs) * 2ULL));
                        }
                    }
                }
            }
        });
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    // Stage 4: Weighted scatter-reduce packed_out [P, H] -> out [M, H] (pure FP32 accum across top_k)
    {
        uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
        partition_rows_cores(M, num_cores, m_start, m_len);
        const uint32_t w_lane = H / kNpuNum;
        const uint32_t row_f32_b = align_up(w_lane, prec_eu_elems(TiuPrec::Fp32)) * 4u;
        const uint32_t row_bf16_b = align_up(w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t bf_addr = alloc(row_bf16_b);
        const uint32_t f_addr = alloc(row_f32_b);
        const uint32_t acc_addr = alloc(row_f32_b);
        const uint32_t wt_s0 = alloc(lmem_tensor_bytes(1u, top_k, TiuPrec::Fp32));
        const uint32_t wt_bc = alloc(lmem_tensor_bytes(kNpuNum, top_k, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        run_for_cores(num_cores, /*parallel=*/(M >= 32u), [&](uint32_t c) {
            if (m_len[c] == 0) return;
            auto& st = cmd_buf.core(c);
            for (uint32_t lm = 0; lm < m_len[c]; ++lm) {
                const uint32_t m = m_start[c] + lm;
                st.emit_dma_tensor(make_s2l_2d(1u, top_k, top_k, DmaFormat::Fp32,
                                               cfg.tag_dyn,
                                               cfg.offset_routing_w + static_cast<uint64_t>(m) * top_k * 4ULL,
                                               wt_s0));
                emit_lane_bcast(st, TiuPrec::Fp32, top_k, wt_bc, wt_s0);

                for (uint32_t k = 0; k < top_k; ++k) {
                    const uint32_t p = route.scatter_pos[m * top_k + k];
                    st.emit_dma_tensor(make_s2l_3d_16lane_strided(
                        1u, w_lane, H, DmaFormat::Bf16,
                        cfg.tag_act, cfg.offset_packed_out + static_cast<uint64_t>(p) * H * 2ULL, bf_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_addr, bf_addr);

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
                    mul.opd1_c_str = align_up(top_k, prec_eu_elems(TiuPrec::Fp32));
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
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf_addr, acc_addr);
                st.emit_dma_tensor(make_l2s_3d_16lane_strided(
                    1u, w_lane, H, DmaFormat::Bf16,
                    bf_addr, cfg.tag_act, cfg.offset_out + static_cast<uint64_t>(m) * H * 2ULL));
            }
        });
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(msg++);
    }
    return peak_lmem;
}

} // namespace cv84x6
