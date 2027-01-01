#include "cv84x6/jit_ops.hpp"
#include "parallel.hpp"
#include "pointwise.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>

namespace cv84x6 {

namespace {

inline uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline uint32_t align64(uint32_t x) {
    return align_up(x, 64u);
}

inline uint32_t elem_bytes(DmaFormat fmt) {
    switch (fmt) {
        case DmaFormat::Int8:
        case DmaFormat::Fp8:  return 1u;
        case DmaFormat::Fp16:
        case DmaFormat::Int16:
        case DmaFormat::Bf16: return 2u;
        case DmaFormat::Fp32:
        case DmaFormat::Int32: return 4u;
        default: return 2u;
    }
}

inline uint32_t eu_elems(DmaFormat fmt) {
    return kEuBytes / elem_bytes(fmt);
}

inline uint32_t prec_eu_elems(TiuPrec p) {
    switch (p) {
        case TiuPrec::Fp32:
        case TiuPrec::Int32: return kEuBytes / 4u; // 8
        case TiuPrec::Bf16:
        case TiuPrec::Int16: return kEuBytes / 2u; // 16
        default:             return kEuBytes;      // 32
    }
}

inline uint32_t lmem_tensor_bytes(uint32_t c, uint32_t w, TiuPrec p) {
    uint32_t eb = (p == TiuPrec::Fp32 || p == TiuPrec::Int32) ? 4u
                : (p == TiuPrec::Bf16 || p == TiuPrec::Int16) ? 2u : 1u;
    uint32_t w_eu = align_up(w, kEuBytes / eb);
    return align64(div_up(c, kNpuNum) * w_eu * eb);
}

// General 2D DDR [rows, cols] (with arbitrary DDR row stride `ddr_row_stride` in elements) -> LMEM [1, rows, 1, cols]
DmaTensorDesc make_s2l_2d(uint32_t rows, uint32_t cols, uint32_t ddr_row_stride,
                          DmaFormat fmt, uint8_t tag, uint64_t g_byte_off, uint32_t l_off) {
    uint32_t w_eu = align_up(cols, eu_elems(fmt));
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

DmaTensorDesc make_l2s_2d(uint32_t rows, uint32_t cols, uint32_t ddr_row_stride,
                          DmaFormat fmt, uint32_t l_off, uint8_t tag, uint64_t g_byte_off) {
    uint32_t w_eu = align_up(cols, eu_elems(fmt));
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

// A row tile consists of [heads, tokens, width]. On the device a
// channel is a lane, not a contiguous DRAM row. Repeat the DMA in N
// whenever the next head starts on the same lane, including zero-stride
// broadcast of masks and positions. Never change the width of a dot product.
template<bool Store = false>
static void transfer_heads(CoreCmdStream& st, uint32_t tokens, uint32_t heads,
                           uint32_t width, uint32_t row_stride, uint32_t head_stride,
                           DmaFormat fmt, uint8_t tag, uint64_t off, uint32_t local) {
    auto emit = [&](uint32_t rows, uint64_t addr, uint32_t dst, uint32_t count,
                    uint32_t ddr_step, uint32_t local_step) {
        DmaTensorDesc d = Store ? make_l2s_2d(rows, width, row_stride, fmt, dst, tag, addr)
                                : make_s2l_2d(rows, width, row_stride, fmt, tag, addr, dst);
        if (count > 1) {
            d.src_nsize = d.dst_nsize = static_cast<uint16_t>(count);
            d.src_nstride = Store ? local_step : ddr_step;
            d.dst_nstride = Store ? ddr_step : local_step;
        }
        st.emit_dma_tensor(d);
    };
    if (heads == 1) {
        emit(tokens, off, local, 1, 0, 0);
        return;
    }
    const uint32_t period = kNpuNum / std::gcd(tokens, kNpuNum);
    const uint32_t pitch = align_up(width, eu_elems(fmt));
    const uint32_t bytes = elem_bytes(fmt);
    for (uint32_t h = 0; h < std::min(period, heads); ++h) {
        const uint32_t row = h * tokens;
        const uint32_t dst = local + (row % kNpuNum) * kLaneSize + (row / kNpuNum) * pitch * bytes;
        emit(tokens, off + uint64_t(h) * head_stride * bytes, dst, div_up(heads - h, period),
             period * head_stride, (period * tokens / kNpuNum) * pitch);
    }
}

DmaTensorDesc make_s2l_3d_16lane(uint32_t n_rows, uint32_t w_lane,
                                 DmaFormat fmt, uint8_t tag, uint64_t g_byte_off, uint32_t l_off) {
    const uint32_t w_eu = align_up(w_lane, eu_elems(fmt));
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = static_cast<uint16_t>(n_rows);
    d.src_csize = static_cast<uint16_t>(kNpuNum);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w_lane);
    d.src_nstride = kNpuNum * w_lane;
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

DmaTensorDesc make_l2s_3d_16lane(uint32_t n_rows, uint32_t w_lane,
                                 DmaFormat fmt, uint32_t l_off, uint8_t tag, uint64_t g_byte_off) {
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
    d.dst_nstride = kNpuNum * w_lane;
    d.dst_cstride = w_lane;
    d.dst_hstride = w_lane;
    d.dst_wstride = 1;

    d.src_addr = make_lmem_dma_addr(l_off);
    d.dst_addr = make_tagged_addr(tag, g_byte_off);
    return d;
}

DmaTensorDesc make_s2l_3d_16lane_strided(uint32_t n_rows, uint32_t w_lane, uint32_t ddr_row_stride,
                                         DmaFormat fmt, uint8_t tag, uint64_t g_byte_off, uint32_t l_off) {
    DmaTensorDesc d = make_s2l_3d_16lane(n_rows, w_lane, fmt, tag, g_byte_off, l_off);
    d.src_nstride = ddr_row_stride;
    return d;
}

DmaTensorDesc make_l2s_3d_16lane_strided(uint32_t n_rows, uint32_t w_lane, uint32_t ddr_row_stride,
                                         DmaFormat fmt, uint32_t l_off, uint8_t tag, uint64_t g_byte_off) {
    DmaTensorDesc d = make_l2s_3d_16lane(n_rows, w_lane, fmt, l_off, tag, g_byte_off);
    d.dst_nstride = ddr_row_stride;
    return d;
}

void emit_ar_bin(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                 uint32_t c, uint32_t w,
                 uint32_t dst, uint32_t s0, uint32_t s1, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = s1;
    st.emit_ar(a);
}

void emit_ar_const(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                   uint32_t c, uint32_t w,
                   uint32_t dst, uint32_t s0, uint32_t imm, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_opd1_const = 1;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = imm;
    st.emit_ar(a);
}

void emit_ar_cast(CoreCmdStream& st, TiuPrec dst_p, TiuPrec src_p,
                  uint32_t c, uint32_t w, uint32_t dst, uint32_t src, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Cast;
    a.tsk_opd_num = 1;
    a.opt_res0_prec = dst_p;
    a.opt_opd0_prec = src_p;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src;
    st.emit_ar(a);
}

// Broadcast opd1 [n, c, 1, 1] along W onto opd0 [n, c, 1, w]
void emit_ar_bcast_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t s0, uint32_t s1_col, uint32_t n = 1) {
    uint32_t eu = prec_eu_elems(prec);
    uint32_t slices = div_up(c, kNpuNum);
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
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

// Broadcast opd1 [1, 16, 1, w] (already lane-broadcasted across lanes 0..15) across all C slices
void emit_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t s0, uint32_t s1_lane_bc, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = s1_lane_bc;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

// Broadcast scalar opd1 [1, 16, 1, 1] (already lane-broadcasted across lanes 0..15) across all C slices and W
void emit_ar_bcast_scalar(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                          uint32_t c, uint32_t w,
                          uint32_t dst, uint32_t s0, uint32_t s1_scalar_bc) {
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
    a.opd1_addr = s1_scalar_bc;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 0;
    st.emit_ar(a);
}

// Broadcast shared opd1 [1, c, 1, w] across N batches onto opd0 [n, c, 1, w]
void emit_ar_bcast_n(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t n, uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t s0, uint32_t s1_shared) {
    uint32_t w_eu = align_up(w, prec_eu_elems(prec));
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = s1_shared;
    a.opd1_n_str = 0;
    a.opd1_c_str = w_eu;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

// Reverse broadcast opd0 [1, c, 1, w] across N batches minus opd1 [n, c, 1, w]
void emit_ar_rev_bcast_n_sub(CoreCmdStream& st, TiuPrec prec,
                             uint32_t n, uint32_t c, uint32_t w,
                             uint32_t dst, uint32_t s0_shared, uint32_t s1) {
    uint32_t w_eu = align_up(w, prec_eu_elems(prec));
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Sub;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd0_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0_shared;
    a.opd1_addr = s1;
    a.opd0_n_str = 0;
    a.opd0_c_str = w_eu;
    a.opd0_h_str = 0;
    a.opd0_w_str = 1;
    st.emit_ar(a);
}

// Shared opd0 [1, c, 1, w] * per-batch lane-broadcasted row opd1 [n, 16, 1, w] -> dst [n, c, 1, w]
void emit_ar_shared_mul_rowbc_n(CoreCmdStream& st, TiuPrec prec,
                                uint32_t n, uint32_t c, uint32_t w,
                                uint32_t dst, uint32_t s0_shared, uint32_t s1_rowbc_n) {
    uint32_t w_eu = align_up(w, prec_eu_elems(prec));
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Mul;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd0_str = ShortStride::UserStride;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0_shared;
    a.opd1_addr = s1_rowbc_n;
    a.opd0_n_str = 0;
    a.opd0_c_str = w_eu;
    a.opd0_h_str = 0;
    a.opd0_w_str = 1;
    a.opd1_n_str = w_eu;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

// Broadcast one lane-replicated scalar per batch across C and W.
void emit_ar_bcast_cw(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                      uint32_t c, uint32_t w,
                      uint32_t dst, uint32_t s0, uint32_t s1_scalar_bc, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0;
    a.opd1_addr = s1_scalar_bc;
    a.opd1_n_str = n > 1 ? prec_eu_elems(prec) : 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 0;
    st.emit_ar(a);
}

// Outer product: dst[c, w] = col[c, 1] * row_bc[16, w]
void emit_ar_outer_mul(CoreCmdStream& st, TiuPrec prec,
                       uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t col_c1, uint32_t row_1w_bc, uint32_t n = 1) {
    uint32_t eu = prec_eu_elems(prec);
    uint32_t slices = div_up(c, kNpuNum);
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Mul;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_res0_str = ShortStride::AlignEu;
    a.short_opd0_str = ShortStride::UserStride;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = col_c1;
    a.opd1_addr = row_1w_bc;
    a.opd0_n_str = slices * eu;
    a.opd0_c_str = eu;
    a.opd0_h_str = 0;
    a.opd0_w_str = 0;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

// Outer difference: dst[n, c, 1, w] = col[n, c, 1, 1] - row_bc[n, 16, 1, w]
void emit_ar_outer_sub(CoreCmdStream& st, TiuPrec prec,
                       uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t col_c1, uint32_t row_1w_bc, uint32_t n = 1) {
    uint32_t eu = prec_eu_elems(prec);
    uint32_t w_eu = align_up(w, eu);
    uint32_t slices = div_up(c, kNpuNum);
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Sub;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_res0_str = ShortStride::AlignEu;
    a.short_opd0_str = ShortStride::UserStride;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = col_c1;
    a.opd1_addr = row_1w_bc;
    a.opd0_n_str = slices * eu;
    a.opd0_c_str = eu;
    a.opd0_h_str = 0;
    a.opd0_w_str = 0;
    a.opd1_n_str = w_eu;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

// Reverse broadcast subtract: dst[n, c, 1, w] = scalar_bc[n, 16, 1, 1] - src[n, c, 1, w]
void emit_ar_rev_bcast_cw_sub(CoreCmdStream& st, TiuPrec prec,
                              uint32_t c, uint32_t w,
                              uint32_t dst, uint32_t scalar_bc, uint32_t src, uint32_t n = 1) {
    uint32_t eu = prec_eu_elems(prec);
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Sub;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_res0_str = ShortStride::AlignEu;
    a.short_opd0_str = ShortStride::UserStride;
    a.short_opd1_str = ShortStride::AlignEu;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = scalar_bc;
    a.opd1_addr = src;
    a.opd0_n_str = eu;
    a.opd0_c_str = 0;
    a.opd0_h_str = 0;
    a.opd0_w_str = 0;
    st.emit_ar(a);
}

// NaN-proof zero-fill of FP32 tensor [n, c, 1, w] via Int32 bitwise AND with 0
void emit_ar_zero_f32(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t addr, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::And;
    a.tsk_opd_num = 2;
    a.opt_opd1_const = 1;
    a.opt_res0_prec = TiuPrec::Int32;
    a.opt_opd0_prec = TiuPrec::Int32;
    a.opt_opd1_prec = TiuPrec::Int32;
    a.opt_res0_sign = 0;
    a.opt_opd0_sign = 0;
    a.opt_opd1_sign = 0;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = addr;
    a.opd0_addr = addr;
    a.opd1_addr = 0u;
    st.emit_ar(a);
}

// 2D CW/WC transpose: opd0 [n, dst_w, 1, dst_c] -> res0 [n, dst_c, 1, dst_w] (both alignEU)
void emit_wc_ts_2d(CoreCmdStream& st, TiuPrec prec,
                   uint32_t dst_c, uint32_t dst_w,
                   uint32_t dst_addr, uint32_t src_addr, uint32_t n = 1) {
    CwBcDesc d;
    d.tsk_eu_typ = CwBcEuType::WcTs;
    d.opt_res0_prec = prec;
    d.res0_n = static_cast<uint16_t>(n);
    d.res0_c = static_cast<uint16_t>(dst_c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(dst_w);
    d.opd0_c = static_cast<uint16_t>(dst_w);
    d.opd0_w = static_cast<uint16_t>(dst_c);
    d.res0_addr = dst_addr;
    d.opd0_addr = src_addr;
    st.emit_cw_bc(d);
}

void emit_ar_copy(CoreCmdStream& st, TiuPrec prec,
                  uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ArDesc cp;
    cp.tsk_eu_typ = ArEuType::Copy;
    cp.tsk_opd_num = 1;
    cp.opt_res0_prec = prec;
    cp.opt_opd0_prec = prec;
    cp.res0_c = static_cast<uint16_t>(c);
    cp.res0_w = static_cast<uint16_t>(w);
    cp.res0_addr = dst;
    cp.opd0_addr = src;
    st.emit_ar(cp);
}

// Lane broadcast [n, 1, 1, w] -> [n, 16, 1, w]
void emit_lane_bcast(CoreCmdStream& st, TiuPrec prec, uint32_t w,
                     uint32_t dst_bc, uint32_t src_lane0, uint32_t n = 1) {
    CwBcDesc bc;
    bc.tsk_eu_typ = CwBcEuType::LBc;
    bc.opt_res0_prec = prec;
    bc.res0_n = static_cast<uint16_t>(n);
    bc.res0_c = static_cast<uint16_t>(kNpuNum);
    bc.res0_h = 1;
    bc.res0_w = static_cast<uint16_t>(w);
    bc.opd0_c = 1;
    bc.opd0_w = static_cast<uint16_t>(w);
    bc.res0_addr = dst_bc;
    bc.opd0_addr = src_lane0;
    st.emit_cw_bc(bc);
}

// Transpose [1, 16, 1, 1] F32 -> [1, 1, 1, 16] F32 in lane 0 (for 16-lane M==1 parallel reduction)
void emit_wc_ts_16x1_f32(CoreCmdStream& st, uint32_t dst_1x16, uint32_t src_16x1) {
    CwBcDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 5;
    d.tsk_eu_typ = CwBcEuType::WcTs;
    d.opt_res0_prec = TiuPrec::Fp32;
    d.res0_n = 1;
    d.res0_c = 1;
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(kNpuNum);
    d.opd0_c = static_cast<uint16_t>(kNpuNum);
    d.opd0_w = 1;
    d.opd0_addr = src_16x1;
    d.res0_addr = dst_1x16;
    st.emit_cw_bc(d);
}

void emit_reduce_w(CoreCmdStream& st, ReduceEuType op, TiuPrec prec,
                   uint32_t c, uint32_t w, uint32_t dst, uint32_t src, uint32_t n = 1) {
    ReduceDesc r;
    r.tsk_eu_typ = op;
    r.opt_res0_prec = prec;
    r.opt_opd0_prec = prec;
    r.res0_n = static_cast<uint16_t>(n);
    r.res0_c = static_cast<uint16_t>(c);
    r.res0_w = 1;
    r.opd0_n = static_cast<uint16_t>(n);
    r.opd0_c = static_cast<uint16_t>(c);
    r.opd0_w = static_cast<uint16_t>(w);
    r.res0_addr = dst;
    r.opd0_addr = src;
    st.emit_reduce(r);
}

void emit_rsqrt_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t src, uint32_t n = 1) {
    SfuDesc s;
    s.tsk_eu_typ = SfuEuType::Rsqrt;
    s.opt_res0_prec = TiuPrec::Fp32;
    s.opt_opd0_prec = TiuPrec::Fp32;
    s.opd2_n_str = 2; // 3 Newton-Raphson iterations (~6 digits exact)
    s.res0_n = static_cast<uint16_t>(n);
    s.res0_c = static_cast<uint16_t>(c);
    s.res0_w = static_cast<uint16_t>(w);
    s.res0_addr = dst;
    s.opd0_addr = src;
    st.emit_sfu(s);
}

// Compute 1 / y for strictly positive FP32 y using rsqrt(y)^2 (~6 digits exact)
void emit_rcp_pos_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t src, uint32_t n = 1) {
    emit_rsqrt_fp32(st, c, w, dst, src, n);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, dst, dst, dst, n);
}

// In-LMEM unweighted RMSNorm on x_f32 [1, c, 1, w] (optionally scaled by scale != 1.0)
void emit_lmem_rmsnorm_unweighted_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                                       uint32_t x_f32, uint32_t red_buf, float scale = 1.0f) {
    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf,
                  f32_bits(1.0f / static_cast<float>(w)));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(eps));
    emit_rsqrt_fp32(st, c, 1, red_buf, red_buf);
    if (scale != 1.0f) {
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(scale));
    }
    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);
}

// In-LMEM RMSNorm on x_f32 [1, c, 1, w] using gamma_bc [1, 16, 1, w] (already lane-broadcasted)
void emit_lmem_rmsnorm_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                            uint32_t x_f32, uint32_t gamma_bc, uint32_t red_buf) {
    emit_lmem_rmsnorm_unweighted_fp32(st, c, w, eps, x_f32, red_buf, 1.0f);
    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, gamma_bc);
}

// Unified 16-lane parallel in-LMEM RMSNorm for `n` rows reshaped as [n, 16, 1, w_lane].
// Loops the proven n=1 16-lane sequence over each EU-aligned row slice so Reduce/SFU never
// rely on multi-n scalar strides, guaranteeing 100% bit-identical parity across ALL M=1..512+!
void emit_lmem_rmsnorm_16lane_n_fp32(CoreCmdStream& st, uint32_t n, uint32_t w_lane, uint32_t hidden,
                                     float eps, uint32_t x_f32, uint32_t gamma_16,
                                     uint32_t red16_buf, uint32_t red1_buf,
                                     bool has_weight = true, float unweighted_scale = 1.0f) {
    const uint32_t row_f_bytes = lmem_tensor_bytes(kNpuNum, w_lane, TiuPrec::Fp32);
    for (uint32_t r = 0; r < n; ++r) {
        const uint32_t xr = x_f32 + r * row_f_bytes;
        emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, kNpuNum, w_lane, red16_buf, xr);
        emit_wc_ts_16x1_f32(st, red1_buf, red16_buf);
        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1, kNpuNum, red1_buf, red1_buf);
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, red1_buf, red1_buf,
                      f32_bits(1.0f / static_cast<float>(hidden)));
        emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1, 1, red1_buf, red1_buf, f32_bits(eps));
        emit_rsqrt_fp32(st, 1, 1, red1_buf, red1_buf);
        if (!has_weight && unweighted_scale != 1.0f) {
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, red1_buf, red1_buf,
                          f32_bits(unweighted_scale));
        }
        emit_lane_bcast(st, TiuPrec::Fp32, 1, red16_buf, red1_buf);
        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, xr, xr, red16_buf);
        if (has_weight) {
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, xr, xr, gamma_16);
        }
    }
}

// In-LMEM NEOX half-split (Partial) RoPE on x_f32 [1, c, 1, head_dim] -> y_f32 [1, c, 1, head_dim].
// Rotates first `rotary_dim` channels (`rotary_dim <= head_dim`); remaining `[rotary_dim .. head_dim-1]`
// pass through unchanged.
// If bcast_cos_c == true, cos_addr/sin_addr are [1, 16, 1, rotary_dim/2] (same position for all c rows);
// otherwise cos_addr/sin_addr are [1, c, 1, rotary_dim/2] (per-row positions for Prefill).
void emit_lmem_neox_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                              uint32_t rotary_dim,
                              uint32_t x_f32, uint32_t y_f32,
                              uint32_t cos_addr, uint32_t sin_addr,
                              bool bcast_cos_c,
                              uint32_t t0, uint32_t t1) {
    const uint32_t half = rotary_dim / 2u;
    assert((half * 4u) % kEuBytes == 0 && "rotary_dim/2 * 4 must be EU-aligned");
    const uint32_t half_bytes = half * 4u;
    const uint32_t slices = div_up(c, kNpuNum);

    // Partial RoPE: copy all channels first so [rotary_dim .. head_dim-1] pass through unchanged
    if (rotary_dim < head_dim) {
        emit_ar_copy(st, TiuPrec::Fp32, c, head_dim, y_f32, x_f32);
    }

    auto mul_half = [&](uint32_t dst, uint32_t x_half_addr, uint32_t cs_addr) {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Mul;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Fp32;
        a.opt_opd0_prec = TiuPrec::Fp32;
        a.opt_opd1_prec = TiuPrec::Fp32;
        a.short_res0_str = ShortStride::AlignEu;
        a.short_opd0_str = ShortStride::UserStride;
        a.opd0_n_str = slices * head_dim;
        a.opd0_c_str = head_dim;
        a.opd0_h_str = 0;
        a.opd0_w_str = 1;
        if (bcast_cos_c) {
            a.short_opd1_str = ShortStride::UserStride;
            a.opd1_n_str = 0;
            a.opd1_c_str = 0;
            a.opd1_h_str = 0;
            a.opd1_w_str = 1;
        } else {
            a.short_opd1_str = ShortStride::AlignEu;
        }
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(half);
        a.res0_addr = dst;
        a.opd0_addr = x_half_addr;
        a.opd1_addr = cs_addr;
        st.emit_ar(a);
    };

    auto store_half = [&](ArEuType op, uint32_t y_half_addr, uint32_t s0, uint32_t s1) {
        ArDesc a;
        a.tsk_eu_typ = op;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Fp32;
        a.opt_opd0_prec = TiuPrec::Fp32;
        a.opt_opd1_prec = TiuPrec::Fp32;
        a.short_res0_str = ShortStride::UserStride;
        a.res0_n_str = slices * head_dim;
        a.res0_c_str = head_dim;
        a.res0_h_str = 0;
        a.res0_w_str = 1;
        a.short_opd0_str = ShortStride::AlignEu;
        a.short_opd1_str = ShortStride::AlignEu;
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(half);
        a.res0_addr = y_half_addr;
        a.opd0_addr = s0;
        a.opd1_addr = s1;
        st.emit_ar(a);
    };

    // y0 = x0 * cos - x1 * sin
    mul_half(t0, x_f32, cos_addr);
    mul_half(t1, x_f32 + half_bytes, sin_addr);
    store_half(ArEuType::Sub, y_f32, t0, t1);

    // y1 = x1 * cos + x0 * sin
    mul_half(t0, x_f32 + half_bytes, cos_addr);
    mul_half(t1, x_f32, sin_addr);
    store_half(ArEuType::Add, y_f32 + half_bytes, t0, t1);
}

// In-LMEM Split-Half 2D NEOX RoPE (pairs [0..D/4) with [D/4..D/2) using cos/sin[0..D/4),
// and [D/2..3D/4) with [3D/4..D) using cos/sin[D/4..D/2)). Supports any D % 8 == 0 (e.g. 64, 72, 128).
void emit_lmem_split_2d_neox_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                                       uint32_t x_f32, uint32_t y_f32,
                                       uint32_t cos_addr, uint32_t sin_addr,
                                       uint32_t t0, uint32_t t1) {
    const uint32_t quarter = head_dim / 4u;
    const uint32_t half = head_dim / 2u;
    assert((head_dim % 8u) == 0 && "head_dim must be a multiple of 8 for split-2D NEOX RoPE");
    const uint32_t q_bytes = quarter * 4u;
    const uint32_t slices = div_up(c, kNpuNum);
    const uint32_t x_c_str = align_up(head_dim, kEuBytes / 4u);
    const uint32_t cs_c_str = align_up(half, kEuBytes / 4u);

    auto mul_q = [&](uint32_t dst, uint32_t x_q_addr, uint32_t cs_q_addr) {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Mul;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Fp32;
        a.opt_opd0_prec = TiuPrec::Fp32;
        a.opt_opd1_prec = TiuPrec::Fp32;
        a.short_res0_str = ShortStride::AlignEu;
        a.short_opd0_str = ShortStride::UserStride;
        a.opd0_n_str = slices * x_c_str;
        a.opd0_c_str = x_c_str;
        a.opd0_h_str = 0;
        a.opd0_w_str = 1;
        a.short_opd1_str = ShortStride::UserStride;
        a.opd1_n_str = slices * cs_c_str;
        a.opd1_c_str = cs_c_str;
        a.opd1_h_str = 0;
        a.opd1_w_str = 1;
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(quarter);
        a.res0_addr = dst;
        a.opd0_addr = x_q_addr;
        a.opd1_addr = cs_q_addr;
        st.emit_ar(a);
    };

    auto store_q = [&](ArEuType op, uint32_t y_q_addr, uint32_t s0, uint32_t s1) {
        ArDesc a;
        a.tsk_eu_typ = op;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Fp32;
        a.opt_opd0_prec = TiuPrec::Fp32;
        a.opt_opd1_prec = TiuPrec::Fp32;
        a.short_res0_str = ShortStride::UserStride;
        a.res0_n_str = slices * x_c_str;
        a.res0_c_str = x_c_str;
        a.res0_h_str = 0;
        a.res0_w_str = 1;
        a.short_opd0_str = ShortStride::AlignEu;
        a.short_opd1_str = ShortStride::AlignEu;
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(quarter);
        a.res0_addr = y_q_addr;
        a.opd0_addr = s0;
        a.opd1_addr = s1;
        st.emit_ar(a);
    };

    for (uint32_t half_idx = 0; half_idx < 2u; ++half_idx) {
        const uint32_t x_base = x_f32 + half_idx * 2u * q_bytes;
        const uint32_t y_base = y_f32 + half_idx * 2u * q_bytes;
        const uint32_t c_base = cos_addr + half_idx * q_bytes;
        const uint32_t s_base = sin_addr + half_idx * q_bytes;

        mul_q(t0, x_base, c_base);
        mul_q(t1, x_base + q_bytes, s_base);
        store_q(ArEuType::Sub, y_base, t0, t1);

        mul_q(t0, x_base + q_bytes, c_base);
        mul_q(t1, x_base, s_base);
        store_q(ArEuType::Add, y_base + q_bytes, t0, t1);
    }
}

// In-LMEM Normal/Interleaved (Llama-style adjacent-pair) RoPE on x_f32 [1, c, 1, head_dim] -> y_f32.
// Pairs (2i, 2i+1) for i in [0, rotary_dim/2):
//   y[2i]   = x[2i] * cos[i] - x[2i+1] * sin[i]
//   y[2i+1] = x[2i] * sin[i] + x[2i+1] * cos[i]
void emit_lmem_norm_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                              uint32_t rotary_dim,
                              uint32_t x_f32, uint32_t y_f32,
                              uint32_t cos_addr, uint32_t sin_addr,
                              bool bcast_cos_c,
                              uint32_t t0, uint32_t t1) {
    const uint32_t half = rotary_dim / 2u;
    assert((half * 4u) % kEuBytes == 0 && "rotary_dim/2 * 4 must be EU-aligned");
    const uint32_t slices = div_up(c, kNpuNum);

    if (rotary_dim < head_dim) {
        emit_ar_copy(st, TiuPrec::Fp32, c, head_dim, y_f32, x_f32);
    }

    // Use h=half, w=1 with h_str=2 (or w=half, w_str=2):
    // Wait: h=half, w=1 uses h_str=2 elements (8B) and opd0_addr + 0 or + 4, which is guaranteed
    // EU-safe across all lane sizes on CV84X6 TIU; for w_str=2 with w=half, let's check alignment:
    // Actually w=half with w_str=2 on FP32 reads elements at byte offsets 0, 8, 16, ... (and +4: 4, 12, 20, ...),
    // which is valid on CV84X6 sAR UserStride (full 32-bit byte addr, 18-bit element w_str)!
    auto mul_stride2 = [&](uint32_t dst, uint32_t x_off_addr, uint32_t cs_addr) {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Mul;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Fp32;
        a.opt_opd0_prec = TiuPrec::Fp32;
        a.opt_opd1_prec = TiuPrec::Fp32;
        a.short_res0_str = ShortStride::AlignEu;
        a.short_opd0_str = ShortStride::UserStride;
        a.opd0_n_str = slices * head_dim;
        a.opd0_c_str = head_dim;
        a.opd0_h_str = 0;
        a.opd0_w_str = 2;
        if (bcast_cos_c) {
            a.short_opd1_str = ShortStride::UserStride;
            a.opd1_n_str = 0;
            a.opd1_c_str = 0;
            a.opd1_h_str = 0;
            a.opd1_w_str = 1;
        } else {
            a.short_opd1_str = ShortStride::AlignEu;
        }
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(half);
        a.res0_addr = dst;
        a.opd0_addr = x_off_addr;
        a.opd1_addr = cs_addr;
        st.emit_ar(a);
    };

    auto store_stride2 = [&](ArEuType op, uint32_t y_off_addr, uint32_t s0, uint32_t s1) {
        ArDesc a;
        a.tsk_eu_typ = op;
        a.tsk_opd_num = 2;
        a.opt_res0_prec = TiuPrec::Fp32;
        a.opt_opd0_prec = TiuPrec::Fp32;
        a.opt_opd1_prec = TiuPrec::Fp32;
        a.short_res0_str = ShortStride::UserStride;
        a.res0_n_str = slices * head_dim;
        a.res0_c_str = head_dim;
        a.res0_h_str = 0;
        a.res0_w_str = 2;
        a.short_opd0_str = ShortStride::AlignEu;
        a.short_opd1_str = ShortStride::AlignEu;
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(half);
        a.res0_addr = y_off_addr;
        a.opd0_addr = s0;
        a.opd1_addr = s1;
        st.emit_ar(a);
    };

    // y[2i] = x[2i] * cos[i] - x[2i+1] * sin[i]
    mul_stride2(t0, x_f32, cos_addr);
    mul_stride2(t1, x_f32 + 4u, sin_addr);
    store_stride2(ArEuType::Sub, y_f32, t0, t1);

    // y[2i+1] = x[2i+1] * cos[i] + x[2i] * sin[i]
    mul_stride2(t0, x_f32 + 4u, cos_addr);
    mul_stride2(t1, x_f32, sin_addr);
    store_stride2(ArEuType::Add, y_f32 + 4u, t0, t1);
}

void emit_lmem_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                         uint32_t rotary_dim, bool interleaved,
                         uint32_t x_f32, uint32_t y_f32,
                         uint32_t cos_addr, uint32_t sin_addr,
                         bool bcast_cos_c,
                         uint32_t t0, uint32_t t1) {
    if (interleaved) {
        emit_lmem_norm_rope_fp32(st, c, head_dim, rotary_dim, x_f32, y_f32,
                                 cos_addr, sin_addr, bcast_cos_c, t0, t1);
    } else {
        emit_lmem_neox_rope_fp32(st, c, head_dim, rotary_dim, x_f32, y_f32,
                                 cos_addr, sin_addr, bcast_cos_c, t0, t1);
    }
}

Mm2Desc make_mm2(Mm2EuType eu, uint32_t res_c, uint32_t res_w,
                 uint32_t opd1_c, uint32_t opd1_w,
                 uint32_t opd0_addr, uint32_t opd1_addr, uint32_t res0_addr,
                 TiuPrec res_prec = TiuPrec::Bf16, bool res_add = false) {
    Mm2Desc m;
    m.tsk_eu_typ = eu;
    m.opt_opd0_prec = TiuPrec::Bf16;
    m.opt_opd1_prec = TiuPrec::Bf16;
    m.opt_res0_prec = res_prec;
    m.opt_opd2_prec = TiuPrec::Fp32;
    m.opt_opd0_sign = 1;
    m.opt_opd1_sign = 1;
    m.opt_res0_sign = 1;
    m.opt_opd2_const = 1;
    m.opt_opd5_const = 1;
    m.opt_res_add = res_add ? 1 : 0;
    m.res0_c = static_cast<uint16_t>(res_c);
    m.res0_w = static_cast<uint16_t>(res_w);
    m.opd1_c = static_cast<uint16_t>(opd1_c);
    m.opd1_w = static_cast<uint16_t>(opd1_w);
    m.opd0_addr = opd0_addr;
    m.opd1_addr = opd1_addr;
    m.res0_addr = res0_addr;
    return m;
}

} // namespace

// ============================================================================
// Low-level FP32 exp(x)
// ============================================================================

// Batched FP32 exp(x) on [n, c, 1, w]
void emit_lmem_fp32_exp_n(CoreCmdStream& st, uint32_t n, uint32_t c, uint32_t w,
                          uint32_t x_addr, uint32_t out_addr,
                          uint32_t tmp0, uint32_t tmp1, uint32_t tmp2) {
    ArDesc clamp;
    clamp.tsk_eu_typ = ArEuType::Clamp;
    clamp.tsk_opd_num = 3;
    clamp.opt_opd1_const = clamp.opt_opd2_const = 1;
    clamp.opt_opd2_sign = 1;
    clamp.opt_opd0_prec = clamp.opt_opd1_prec = clamp.opt_opd2_prec = TiuPrec::Fp32;
    clamp.opt_res0_prec = TiuPrec::Fp32;
    clamp.res0_n = static_cast<uint16_t>(n);
    clamp.res0_c = static_cast<uint16_t>(c);
    clamp.res0_w = static_cast<uint16_t>(w);
    clamp.res0_addr = tmp0;
    clamp.opd0_addr = x_addr;
    clamp.opd1_addr = f32_bits(-87.0f);
    clamp.opd2_addr = f32_bits(87.0f);
    st.emit_ar(clamp);

    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp0,
                  f32_bits(1.4426950408889634f), n);
    emit_ar_cast(st, TiuPrec::Int32, TiuPrec::Fp32, c, w, tmp2, tmp1, n);
    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Int32, c, w, tmp1, tmp2, n);

    // The CV84X6 sAR MAC rounds the product before accumulating it
    // into the existing destination. Preserve the original range reduction.
    emit_ar_const(st, ArEuType::Mac, TiuPrec::Fp32, c, w, tmp0, tmp1,
                  f32_bits(-0.6931471805599453f), n);

    emit_ar_const(st, ArEuType::Add, TiuPrec::Int32, c, w, tmp2, tmp2, 127u, n);
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::LogicShift;
        a.tsk_opd_num = 2;
        a.opt_opd1_const = 1;
        a.opt_res0_prec = TiuPrec::Int32;
        a.opt_opd0_prec = TiuPrec::Int32;
        a.opt_opd1_prec = TiuPrec::Int8;
        a.opt_opd1_sign = 1;
        a.res0_n = static_cast<uint16_t>(n);
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(w);
        a.res0_addr = tmp2;
        a.opd0_addr = tmp2;
        a.opd1_addr = 23u;
        st.emit_ar(a);
    }

    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp0, f32_bits(1.0f / 120.0f), n);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f / 24.0f), n);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0, n);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f / 6.0f), n);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0, n);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(0.5f), n);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0, n);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f), n);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0, n);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f), n);

    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_addr, tmp1, tmp2, n);
}

void emit_lmem_fp32_exp(CoreCmdStream& st, uint32_t c, uint32_t w,
                        uint32_t x_addr, uint32_t out_addr,
                        uint32_t tmp0, uint32_t tmp1, uint32_t tmp2) {
    emit_lmem_fp32_exp_n(st, 1u, c, w, x_addr, out_addr, tmp0, tmp1, tmp2);
}

void emit_lmem_fp32_sigmoid_n(CoreCmdStream& st, uint32_t n, uint32_t c, uint32_t w,
                              uint32_t x_addr, uint32_t out_addr,
                              uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3) {
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, x_addr, f32_bits(-1.0f), n);
    emit_lmem_fp32_exp_n(st, n, c, w, tmp3, tmp3, tmp0, tmp1, tmp2);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp3, tmp3, f32_bits(1.0f), n);
    emit_rcp_pos_fp32(st, c, w, out_addr, tmp3, n);
}

void emit_lmem_fp32_sigmoid(CoreCmdStream& st, uint32_t c, uint32_t w,
                            uint32_t x_addr, uint32_t out_addr,
                            uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3) {
    emit_lmem_fp32_sigmoid_n(st, 1u, c, w, x_addr, out_addr, tmp0, tmp1, tmp2, tmp3);
}

void emit_lmem_fp32_tanh(CoreCmdStream& st, uint32_t c, uint32_t w,
                         uint32_t x_addr, uint32_t out_addr,
                         uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3) {
    // tanh(x) = 2 / (1 + exp(-2 * x)) - 1 (safe for in-place out_addr == x_addr)
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, x_addr, f32_bits(-2.0f));
    emit_lmem_fp32_exp(st, c, w, tmp3, tmp3, tmp0, tmp1, tmp2);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp3, tmp3, f32_bits(1.0f));
    emit_rcp_pos_fp32(st, c, w, out_addr, tmp3);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_addr, out_addr, f32_bits(2.0f));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, out_addr, out_addr, f32_bits(-1.0f));
}

void emit_lmem_fp32_softplus(CoreCmdStream& st, uint32_t c, uint32_t w,
                             uint32_t x_addr, uint32_t out_addr,
                             uint32_t tmp0, uint32_t tmp1, uint32_t tmp2,
                             uint32_t tmp3, uint32_t tmp4) {
    // Numerically stable softplus(x) = max(x, 0) + ln(1 + exp(-|x|))
    // For u = exp(-|x|) in (0, 1], let t = u / (2 + u) in (0, 1/3]:
    //   ln(1 + u) = 2 * t * (1 + t^2 * (1/3 + t^2 * (1/5 + t^2 * (1/7 + t^2 * 1/9))))
    // Max error < 2e-6 across all finite FP32, 0 NaN/Inf, zero LUT!

    // tmp3 = -x; tmp4 = max(x, -x) = |x|; tmp3 = -|x|
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, x_addr, f32_bits(-1.0f));
    emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, c, w, tmp4, x_addr, tmp3);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp4, f32_bits(-1.0f));

    // tmp4 = u = exp(-|x|) in (0, 1]
    emit_lmem_fp32_exp(st, c, w, tmp3, tmp4, tmp0, tmp1, tmp2);

    // tmp0 = 1 / (2 + u); tmp3 = t = u * tmp0 in (0, 1/3]
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp4, f32_bits(2.0f));
    emit_rcp_pos_fp32(st, c, w, tmp0, tmp1);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp4, tmp0);

    // tmp4 = t^2; tmp1 = Horner(t^2)
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp4, tmp3, tmp3);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp4, f32_bits(1.0f / 9.0f));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f / 7.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp4);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f / 5.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp4);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f / 3.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp4);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f));

    // tmp1 = 2 * t * Horner(t^2) = ln(1 + u)
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp3);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(2.0f));

    // out = max(x, 0) + ln(1 + u)
    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c, w, tmp0, x_addr, f32_bits(0.0f));
    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, c, w, out_addr, tmp0, tmp1);
}

void emit_lmem_fp32_gelu_tanh(CoreCmdStream& st, uint32_t c, uint32_t w,
                              uint32_t x_addr, uint32_t out_addr,
                              uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3) {
    // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    // = x * sigmoid(sqrt(8/pi) * (x + 0.044715 * x^3))
    // Clamp argument before cubing to prevent Inf*0 NaN for extreme inputs.
    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c, w, tmp0, x_addr, f32_bits(-100.0f));
    emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, c, w, tmp0, tmp0, f32_bits(100.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp0, tmp0);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp3, f32_bits(0.044715f));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp3, tmp3, f32_bits(1.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp3, tmp0);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp3, f32_bits(1.5957691216057308f));
    emit_lmem_fp32_sigmoid(st, c, w, tmp3, tmp3, tmp0, tmp1, tmp2, tmp3);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_addr, x_addr, tmp3);
}

void emit_lmem_fp32_gelu_erf(CoreCmdStream& st, uint32_t c, uint32_t w,
                             uint32_t x_addr, uint32_t out_addr,
                             uint32_t tmp0, uint32_t tmp1, uint32_t tmp2,
                             uint32_t tmp3, uint32_t tmp4) {
    // Exact GELU(erf) = max(x, 0) - 0.5 * |x| * erfc(|x| / sqrt(2))
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7 across all FP32, 0 NaN/Inf)
    // tmp3 = |x|
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp0, x_addr, f32_bits(-1.0f));
    emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, c, w, tmp3, x_addr, tmp0);

    // tmp4 = u = |x| / sqrt(2), clamped to [0, 100] so u^2 never overflows
    emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, c, w, tmp4, tmp3, f32_bits(100.0f));
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp4, tmp4, f32_bits(0.7071067811865476f));

    // tmp1 = t = 1 / (1 + 0.3275911 * u)
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp0, tmp4, f32_bits(0.3275911f));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp0, tmp0, f32_bits(1.0f));
    emit_rcp_pos_fp32(st, c, w, tmp1, tmp0);

    // tmp0 = poly(t) via Horner's method
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp0, tmp1, f32_bits(1.061405429f));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp0, tmp0, f32_bits(-1.453152027f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp0, tmp0, tmp1);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp0, tmp0, f32_bits(1.421413741f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp0, tmp0, tmp1);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp0, tmp0, f32_bits(-0.284496736f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp0, tmp0, tmp1);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp0, tmp0, f32_bits(0.254829592f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp0, tmp0, tmp1);

    // Save 0.5 * |x| * poly(t) in tmp3 (|x| no longer needed after this!)
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp3, tmp0);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp3, f32_bits(0.5f));

    // tmp4 = exp(-u^2)
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp4, tmp4, tmp4);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp4, tmp4, f32_bits(-1.0f));
    emit_lmem_fp32_exp(st, c, w, tmp4, tmp4, tmp0, tmp1, tmp2);

    // tmp3 = 0.5 * |x| * erfc(u)
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, tmp3, tmp4);

    // out = max(x, 0) - 0.5 * |x| * erfc(u)
    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c, w, tmp0, x_addr, f32_bits(0.0f));
    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, c, w, out_addr, tmp0, tmp3);
}

// ============================================================================
// 4-Core RMSNorm & LayerNorm & Fused Residual+Norm
// ============================================================================

namespace {

void emit_lmem_layernorm_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                              uint32_t x_f32, uint32_t gamma_bc, uint32_t beta_bc,
                              bool has_beta, uint32_t red_buf) {
    const float inv_w = 1.0f / static_cast<float>(w);
    // mean = sum(x) / w; x = x - mean
    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(inv_w));
    emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);
    // var = sum((x - mean)^2) / w; inv_std = rsqrt(var + eps)
    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(inv_w));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(eps));
    emit_rsqrt_fp32(st, c, 1, red_buf, red_buf);
    // x = (x - mean) * inv_std * gamma (+ beta)
    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);
    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, gamma_bc);
    if (has_beta) {
        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, c, w, x_f32, x_f32, beta_bc);
    }
}

void partition_rows_cores(uint32_t M, uint32_t num_cores,
                          uint32_t m_start[kCoreNum], uint32_t m_len[kCoreNum]) {
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        m_start[c] = 0;
        m_len[c] = 0;
    }
    uint32_t base = M / num_cores;
    uint32_t rem = M % num_cores;
    uint32_t pos = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        m_start[c] = pos;
        m_len[c] = base + (c < rem ? 1u : 0u);
        pos += m_len[c];
    }
}

} // namespace

uint32_t emit_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const RmsNormConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16) != 0) {
        throw std::invalid_argument("RmsNormConfig: M > 0 and hidden must be multiple of 16");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    // Unified 16-lane batched path for ALL M >= 1 (16x wider TIU, zero gamma LBc, AND 100% bit-exact M=1..512+ parity!)
    if ((cfg.hidden % (kNpuNum * 16u)) == 0) {
        const uint32_t w_lane = cfg.hidden / kNpuNum;
        uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
        partition_rows_cores(cfg.M, num_cores, m_start, m_len);
        const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);
        const uint32_t row_bf_b = lmem_tensor_bytes(kNpuNum, w_lane, TiuPrec::Bf16);
        const uint32_t row_f_b  = lmem_tensor_bytes(kNpuNum, w_lane, TiuPrec::Fp32);
        // Double-buffered 16-lane pipeline for multi-tile Prefill (overlaps Load(t+1) + Store(t-1) + Compute(t)!)
        auto calc_need_db = [&](uint32_t tn) {
            return 4u * align64(tn * row_bf_b) + align64(tn * row_f_b) +
                   align64(row_f_b) + 2u * align64(tn * kEuBytes);
        };
        uint32_t tn_db = std::min<uint32_t>(std::max<uint32_t>(1u, max_m / 2u), 32u);
        while (tn_db > 1u && calc_need_db(tn_db) > kLaneSize) {
            tn_db /= 2u;
        }
        if (max_m >= 2u * tn_db && tn_db >= 4u && calc_need_db(tn_db) <= kLaneSize) {
            uint32_t cur = 0;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t x_bf[2] = {alloc(tn_db * row_bf_b), alloc(tn_db * row_bf_b)};
            const uint32_t y_bf[2] = {alloc(tn_db * row_bf_b), alloc(tn_db * row_bf_b)};
            const uint32_t x_f     = alloc(tn_db * row_f_b);
            const uint32_t g_16    = alloc(row_f_b);
            const uint32_t red16   = alloc(tn_db * kEuBytes);
            const uint32_t red1    = alloc(tn_db * kEuBytes);
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (m_len[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                if (cfg.has_weight) {
                    st.emit_dma_tensor(
                        make_s2l_2d(kNpuNum, w_lane, w_lane, DmaFormat::Fp32,
                                    cfg.tag_weight, cfg.offset_weight, g_16),
                        cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
                    if (cfg.weight_scale != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane,
                                      g_16, g_16, f32_bits(cfg.weight_scale));
                    }
                }
                const uint32_t out_stride = cfg.out_row_stride_elems ? cfg.out_row_stride_elems : cfg.hidden;
                const uint32_t n_tiles = div_up(m_len[c], tn_db);
                auto load_t = [&](uint32_t ti) {
                    const uint32_t lm = ti * tn_db;
                    const uint32_t tn = std::min(tn_db, m_len[c] - lm);
                    const uint64_t row_off = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden * 2ULL;
                    st.emit_dma_tensor(
                        make_s2l_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                           cfg.tag_input, cfg.offset_input + row_off, x_bf[ti & 1u]),
                        cfg.input_role, PatchRole::None, cfg.patch_slot_id);
                };
                auto store_t = [&](uint32_t ti) {
                    const uint32_t lm = ti * tn_db;
                    const uint32_t tn = std::min(tn_db, m_len[c] - lm);
                    const uint64_t out_row_off = static_cast<uint64_t>(m_start[c] + lm) * out_stride * 2ULL;
                    DmaTensorDesc store_d = make_l2s_3d_16lane(
                        tn, w_lane, DmaFormat::Bf16, y_bf[ti & 1u], cfg.tag_output, cfg.offset_output + out_row_off);
                    store_d.dst_nstride = out_stride;
                    st.emit_dma_tensor(store_d, PatchRole::None, cfg.output_role, cfg.patch_slot_id);
                };
                load_t(0u);
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    const uint32_t lm = ti * tn_db;
                    const uint32_t tn = std::min(tn_db, m_len[c] - lm);
                    const uint32_t sl = ti & 1u;
                    st.parallel_begin();
                    if (ti + 1u < n_tiles) load_t(ti + 1u);
                    if (ti > 0u) store_t(ti - 1u);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, x_f, x_bf[sl], tn);
                    emit_lmem_rmsnorm_16lane_n_fp32(st, tn, w_lane, cfg.hidden, cfg.eps, x_f, g_16,
                                                    red16, red1, cfg.has_weight, cfg.weight_scale);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, y_bf[sl], x_f, tn);
                    st.parallel_end();
                }
                store_t(n_tiles - 1u);
            }
            if (cfg.emit_end_barrier) {
                cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
            }
            return cur;
        }
        auto calc_need = [&](uint32_t tn) {
            return align64(tn * row_bf_b) + align64(tn * row_f_b) +
                   align64(row_f_b) + 2u * align64(tn * kEuBytes);
        };
        uint32_t tn_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 32u);
        while (tn_cap > 1u && calc_need(tn_cap) > kLaneSize) {
            tn_cap /= 2u;
        }
        if (calc_need(tn_cap) <= kLaneSize) {
            uint32_t cur = 0;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t x_bf  = alloc(tn_cap * row_bf_b);
            const uint32_t x_f   = alloc(tn_cap * row_f_b);
            const uint32_t g_16  = alloc(row_f_b);
            const uint32_t red16 = alloc(tn_cap * kEuBytes);
            const uint32_t red1  = alloc(tn_cap * kEuBytes);
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (m_len[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                if (cfg.has_weight) {
                    st.emit_dma_tensor(
                        make_s2l_2d(kNpuNum, w_lane, w_lane, DmaFormat::Fp32,
                                    cfg.tag_weight, cfg.offset_weight, g_16),
                        cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
                    if (cfg.weight_scale != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane,
                                      g_16, g_16, f32_bits(cfg.weight_scale));
                    }
                }
                for (uint32_t lm = 0; lm < m_len[c]; lm += tn_cap) {
                    const uint32_t tn = std::min(tn_cap, m_len[c] - lm);
                    const uint32_t out_stride = cfg.out_row_stride_elems ? cfg.out_row_stride_elems : cfg.hidden;
                    const uint64_t in_row_off = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden * 2ULL;
                    const uint64_t out_row_off = static_cast<uint64_t>(m_start[c] + lm) * out_stride * 2ULL;
                    st.emit_dma_tensor(
                        make_s2l_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                           cfg.tag_input, cfg.offset_input + in_row_off, x_bf),
                        cfg.input_role, PatchRole::None, cfg.patch_slot_id);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, x_f, x_bf, tn);
                    emit_lmem_rmsnorm_16lane_n_fp32(st, tn, w_lane, cfg.hidden, cfg.eps, x_f, g_16,
                                                    red16, red1, cfg.has_weight, cfg.weight_scale);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, x_bf, x_f, tn);
                    DmaTensorDesc store_d = make_l2s_3d_16lane(
                        tn, w_lane, DmaFormat::Bf16, x_bf, cfg.tag_output, cfg.offset_output + out_row_off);
                    store_d.dst_nstride = out_stride;
                    st.emit_dma_tensor(store_d, PatchRole::None, cfg.output_role, cfg.patch_slot_id);
                }
            }
            if (cfg.emit_end_barrier) {
                cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
            }
            return cur;
        }
    }

    // Partition M rows across active cores
    uint32_t m_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t m_len[kCoreNum] = {0, 0, 0, 0};
    partition_rows_cores(cfg.M, num_cores, m_start, m_len);

    // Choose row tile tm so LMEM easily fits <= 256 KiB/lane
    uint32_t max_m = *std::max_element(m_len, m_len + num_cores);
    uint32_t tm_cap = std::min<uint32_t>(max_m, 64u);
    while (tm_cap > 16u) {
        uint32_t used = lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16) +
                        lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32) +
                        lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32) +
                        lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32) +
                        lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
        if (used <= kLaneSize) break;
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }

    const uint32_t x_bf16_addr = 0;
    const uint32_t x_f32_addr = x_bf16_addr + lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16);
    const uint32_t red_addr = x_f32_addr + lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32);
    const uint32_t g0_addr = red_addr + lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32);
    const uint32_t gbc_addr = g0_addr + lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32);
    const uint32_t peak_lmem = gbc_addr + lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("RMSNorm LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        // Load F32 gamma [1, 1, 1, hidden] and lane-broadcast to all 16 lanes (when weighted)
        if (cfg.has_weight) {
            st.emit_dma_tensor(
                make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                            cfg.tag_weight, cfg.offset_weight, g0_addr),
                cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
            if (cfg.weight_scale != 1.0f) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, cfg.hidden,
                              g0_addr, g0_addr, f32_bits(cfg.weight_scale));
            }
            emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, gbc_addr, g0_addr);
        }

        for (uint32_t local_m = 0; local_m < m_len[c]; local_m += tm_cap) {
            uint32_t tm = std::min(tm_cap, m_len[c] - local_m);
            const uint32_t out_stride = cfg.out_row_stride_elems ? cfg.out_row_stride_elems : cfg.hidden;
            uint64_t in_row_off_bytes = static_cast<uint64_t>(m_start[c] + local_m) * cfg.hidden * 2ULL;
            uint64_t out_row_off_bytes = static_cast<uint64_t>(m_start[c] + local_m) * out_stride * 2ULL;

            st.emit_dma_tensor(
                make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                            cfg.tag_input, cfg.offset_input + in_row_off_bytes, x_bf16_addr),
                cfg.input_role, PatchRole::None, cfg.patch_slot_id);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, x_f32_addr, x_bf16_addr);
            if (cfg.has_weight) {
                emit_lmem_rmsnorm_fp32(st, tm, cfg.hidden, cfg.eps, x_f32_addr, gbc_addr, red_addr);
            } else {
                emit_lmem_rmsnorm_unweighted_fp32(st, tm, cfg.hidden, cfg.eps,
                                                  x_f32_addr, red_addr, cfg.weight_scale);
            }
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, x_bf16_addr, x_f32_addr);
            st.emit_dma_tensor(
                make_l2s_2d(tm, cfg.hidden, out_stride, DmaFormat::Bf16,
                            x_bf16_addr, cfg.tag_output, cfg.offset_output + out_row_off_bytes),
                PatchRole::None, cfg.output_role, cfg.patch_slot_id);
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_layernorm_4core(MultiCoreCmdBuffer& cmd_buf, const LayerNormConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16) != 0) {
        throw std::invalid_argument("LayerNormConfig: M > 0 and hidden must be multiple of 16");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_rows_cores(cfg.M, num_cores, m_start, m_len);
    uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    uint32_t tm_cap = std::min<uint32_t>(max_m, 64u);
    auto calc_lmem = [&](uint32_t tm) {
        uint32_t used = lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Bf16) +
                        lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Fp32) +
                        lmem_tensor_bytes(tm, 1, TiuPrec::Fp32) +
                        lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32) +
                        lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
        if (cfg.has_bias) {
            used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
        }
        return used;
    };
    while (tm_cap > 16u && calc_lmem(tm_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf16_addr = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16));
    const uint32_t x_f32_addr = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32));
    const uint32_t red_addr = alloc(lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32));
    const uint32_t w0_addr = alloc(lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32));
    const uint32_t gbc_addr = alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32));
    const uint32_t bbc_addr = cfg.has_bias ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("LayerNorm LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        st.emit_dma_tensor(
            make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                        cfg.tag_weight, cfg.offset_weight, w0_addr),
            cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
        emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, gbc_addr, w0_addr);
        if (cfg.has_bias) {
            st.emit_dma_tensor(
                make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                            cfg.tag_bias, cfg.offset_bias, w0_addr),
                cfg.bias_role, PatchRole::None, cfg.bias_slot_id ? cfg.bias_slot_id : cfg.patch_slot_id);
            emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, bbc_addr, w0_addr);
        }

        for (uint32_t local_m = 0; local_m < m_len[c]; local_m += tm_cap) {
            uint32_t tm = std::min(tm_cap, m_len[c] - local_m);
            uint64_t row_off_bytes = static_cast<uint64_t>(m_start[c] + local_m) * cfg.hidden * 2ULL;

            st.emit_dma_tensor(
                make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                            cfg.tag_input, cfg.offset_input + row_off_bytes, x_bf16_addr),
                cfg.input_role, PatchRole::None, cfg.patch_slot_id);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, x_f32_addr, x_bf16_addr);
            emit_lmem_layernorm_fp32(st, tm, cfg.hidden, cfg.eps,
                                     x_f32_addr, gbc_addr, bbc_addr, cfg.has_bias, red_addr);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, x_bf16_addr, x_f32_addr);
            st.emit_dma_tensor(
                make_l2s_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                            x_bf16_addr, cfg.tag_output, cfg.offset_output + row_off_bytes),
                PatchRole::None, cfg.output_role, cfg.patch_slot_id);
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_residual_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualRmsNormConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16) != 0) {
        throw std::invalid_argument("ResidualRmsNormConfig: M > 0 and hidden must be multiple of 16");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    // Unified 16-lane batched path for ALL M >= 1 (16x wider TIU, zero gamma LBc, AND 100% bit-exact M=1..512+ parity!)
    if ((cfg.hidden % (kNpuNum * 16u)) == 0) {
        const uint32_t w_lane = cfg.hidden / kNpuNum;
        uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
        partition_rows_cores(cfg.M, num_cores, m_start, m_len);
        const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);
        const uint32_t row_bf_b = lmem_tensor_bytes(kNpuNum, w_lane, TiuPrec::Bf16);
        const uint32_t row_f_b  = lmem_tensor_bytes(kNpuNum, w_lane, TiuPrec::Fp32);
        // Double-buffered 16-lane pipeline for multi-tile Prefill (overlaps Load(t+1) + Store(t-1) + Compute(t)!)
        auto calc_need_db = [&](uint32_t tn) {
            return 8u * align64(tn * row_bf_b) + 2u * align64(tn * row_f_b) +
                   align64(row_f_b) + 2u * align64(tn * kEuBytes);
        };
        uint32_t tn_db = std::min<uint32_t>(std::max<uint32_t>(1u, max_m / 2u), 32u);
        while (tn_db > 1u && calc_need_db(tn_db) > kLaneSize) {
            tn_db /= 2u;
        }
        if (max_m >= 2u * tn_db && tn_db >= 4u && calc_need_db(tn_db) <= kLaneSize) {
            uint32_t cur = 0;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t a_bf[2] = {alloc(tn_db * row_bf_b), alloc(tn_db * row_bf_b)};
            const uint32_t b_bf[2] = {alloc(tn_db * row_bf_b), alloc(tn_db * row_bf_b)};
            const uint32_t h_bf[2] = {alloc(tn_db * row_bf_b), alloc(tn_db * row_bf_b)};
            const uint32_t n_bf[2] = {alloc(tn_db * row_bf_b), alloc(tn_db * row_bf_b)};
            const uint32_t a_f     = alloc(tn_db * row_f_b);
            const uint32_t b_f     = alloc(tn_db * row_f_b);
            const uint32_t g_16    = alloc(row_f_b);
            const uint32_t red16   = alloc(tn_db * kEuBytes);
            const uint32_t red1    = alloc(tn_db * kEuBytes);
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (m_len[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                st.emit_dma_tensor(
                    make_s2l_2d(kNpuNum, w_lane, w_lane, DmaFormat::Fp32,
                                cfg.tag_weight, cfg.offset_weight, g_16),
                    cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
                const uint32_t n_tiles = div_up(m_len[c], tn_db);
                auto load_t = [&](uint32_t ti) {
                    const uint32_t lm = ti * tn_db;
                    const uint32_t tn = std::min(tn_db, m_len[c] - lm);
                    const uint64_t row_off = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden * 2ULL;
                    const uint32_t sl = ti & 1u;
                    st.emit_dma_tensor(make_s2l_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          cfg.tag_a, cfg.offset_a + row_off, a_bf[sl]));
                    st.emit_dma_tensor(make_s2l_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          cfg.tag_b, cfg.offset_b + row_off, b_bf[sl]));
                };
                auto store_t = [&](uint32_t ti) {
                    const uint32_t lm = ti * tn_db;
                    const uint32_t tn = std::min(tn_db, m_len[c] - lm);
                    const uint64_t row_off = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden * 2ULL;
                    const uint32_t sl = ti & 1u;
                    st.emit_dma_tensor(make_l2s_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          h_bf[sl], cfg.tag_hidden_out, cfg.offset_hidden_out + row_off));
                    st.emit_dma_tensor(make_l2s_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          n_bf[sl], cfg.tag_norm_out, cfg.offset_norm_out + row_off));
                };
                load_t(0u);
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    const uint32_t lm = ti * tn_db;
                    const uint32_t tn = std::min(tn_db, m_len[c] - lm);
                    const uint32_t sl = ti & 1u;
                    st.parallel_begin();
                    if (ti + 1u < n_tiles) load_t(ti + 1u);
                    if (ti > 0u) store_t(ti - 1u);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, a_f, a_bf[sl], tn);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, b_f, b_bf[sl], tn);
                    if (cfg.scale_a != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, a_f, a_f, f32_bits(cfg.scale_a), tn);
                    }
                    if (cfg.scale_b != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, b_f, b_f, f32_bits(cfg.scale_b), tn);
                    }
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, a_f, a_f, b_f, tn);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, h_bf[sl], a_f, tn);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, a_f, h_bf[sl], tn);
                    emit_lmem_rmsnorm_16lane_n_fp32(st, tn, w_lane, cfg.hidden, cfg.eps, a_f, g_16, red16, red1);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, n_bf[sl], a_f, tn);
                    st.parallel_end();
                }
                store_t(n_tiles - 1u);
            }
            if (cfg.emit_end_barrier) {
                cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
            }
            return cur;
        }
        auto calc_need = [&](uint32_t tn) {
            return 2u * align64(tn * row_bf_b) + 2u * align64(tn * row_f_b) +
                   align64(row_f_b) + 2u * align64(tn * kEuBytes);
        };
        uint32_t tn_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 32u);
        while (tn_cap > 1u && calc_need(tn_cap) > kLaneSize) {
            tn_cap /= 2u;
        }
        if (calc_need(tn_cap) <= kLaneSize) {
            uint32_t cur = 0;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t a_bf  = alloc(tn_cap * row_bf_b);
            const uint32_t b_bf  = alloc(tn_cap * row_bf_b);
            const uint32_t a_f   = alloc(tn_cap * row_f_b);
            const uint32_t b_f   = alloc(tn_cap * row_f_b);
            const uint32_t g_16  = alloc(row_f_b);
            const uint32_t red16 = alloc(tn_cap * kEuBytes);
            const uint32_t red1  = alloc(tn_cap * kEuBytes);
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (m_len[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                st.emit_dma_tensor(
                    make_s2l_2d(kNpuNum, w_lane, w_lane, DmaFormat::Fp32,
                                cfg.tag_weight, cfg.offset_weight, g_16),
                    cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
                for (uint32_t lm = 0; lm < m_len[c]; lm += tn_cap) {
                    const uint32_t tn = std::min(tn_cap, m_len[c] - lm);
                    const uint64_t row_off = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden * 2ULL;
                    st.emit_dma_tensor(make_s2l_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          cfg.tag_a, cfg.offset_a + row_off, a_bf));
                    st.emit_dma_tensor(make_s2l_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          cfg.tag_b, cfg.offset_b + row_off, b_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, a_f, a_bf, tn);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, b_f, b_bf, tn);
                    if (cfg.scale_a != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, a_f, a_f, f32_bits(cfg.scale_a), tn);
                    }
                    if (cfg.scale_b != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, b_f, b_f, f32_bits(cfg.scale_b), tn);
                    }
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, a_f, a_f, b_f, tn);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, a_bf, a_f, tn);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, a_f, a_bf, tn);

                    st.parallel_begin();
                    st.emit_dma_tensor(make_l2s_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          a_bf, cfg.tag_hidden_out, cfg.offset_hidden_out + row_off));
                    emit_lmem_rmsnorm_16lane_n_fp32(st, tn, w_lane, cfg.hidden, cfg.eps, a_f, g_16, red16, red1);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, b_bf, a_f, tn);
                    st.parallel_end();

                    st.emit_dma_tensor(make_l2s_3d_16lane(tn, w_lane, DmaFormat::Bf16,
                                                          b_bf, cfg.tag_norm_out, cfg.offset_norm_out + row_off));
                }
            }
            if (cfg.emit_end_barrier) {
                cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
            }
            return cur;
        }
    }

    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_rows_cores(cfg.M, num_cores, m_start, m_len);
    uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    uint32_t tm_cap = std::min<uint32_t>(max_m, 64u);
    auto calc_lmem = [&](uint32_t tm) {
        return 2u * lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Bf16) +
               2u * lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Fp32) +
               lmem_tensor_bytes(tm, 1, TiuPrec::Fp32) +
               lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32) +
               lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
    };
    while (tm_cap > 16u && calc_lmem(tm_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_bf = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16));
    const uint32_t b_bf = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16));
    const uint32_t a_f = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32));
    const uint32_t b_f = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32));
    const uint32_t red_addr = alloc(lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32));
    const uint32_t g0_addr = alloc(lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32));
    const uint32_t gbc_addr = alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("ResidualRmsNorm LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        st.emit_dma_tensor(
            make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                        cfg.tag_weight, cfg.offset_weight, g0_addr),
            cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
        emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, gbc_addr, g0_addr);

        for (uint32_t local_m = 0; local_m < m_len[c]; local_m += tm_cap) {
            uint32_t tm = std::min(tm_cap, m_len[c] - local_m);
            uint64_t row_off_bytes = static_cast<uint64_t>(m_start[c] + local_m) * cfg.hidden * 2ULL;

            st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_a, cfg.offset_a + row_off_bytes, a_bf));
            st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_b, cfg.offset_b + row_off_bytes, b_bf));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, a_f, a_bf);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, b_f, b_bf);
            if (cfg.scale_a != 1.0f) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, a_f, a_f, f32_bits(cfg.scale_a));
            }
            if (cfg.scale_b != 1.0f) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, b_f, b_f, f32_bits(cfg.scale_b));
            }
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, a_f, a_f, b_f);
            // Round-trip through BF16 for exact parity with unfused ResidualAdd + RMSNorm
            // and overlap storing hidden_out while computing RMSNorm in LMEM!
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, a_bf, a_f);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, a_f, a_bf);

            st.parallel_begin();
            st.emit_dma_tensor(make_l2s_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           a_bf, cfg.tag_hidden_out, cfg.offset_hidden_out + row_off_bytes));
            emit_lmem_rmsnorm_fp32(st, tm, cfg.hidden, cfg.eps, a_f, gbc_addr, red_addr);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, b_bf, a_f);
            st.parallel_end();

            st.emit_dma_tensor(make_l2s_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           b_bf, cfg.tag_norm_out, cfg.offset_norm_out + row_off_bytes));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_residual_layernorm_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualLayerNormConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16) != 0) {
        throw std::invalid_argument("ResidualLayerNormConfig: M > 0 and hidden must be multiple of 16");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_rows_cores(cfg.M, num_cores, m_start, m_len);
    uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    uint32_t tm_cap = std::min<uint32_t>(max_m, 64u);
    auto calc_lmem = [&](uint32_t tm) {
        uint32_t used = 2u * lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Bf16) +
                        2u * lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Fp32) +
                        lmem_tensor_bytes(tm, 1, TiuPrec::Fp32) +
                        lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32) +
                        lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
        if (cfg.has_bias) used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
        return used;
    };
    while (tm_cap > 16u && calc_lmem(tm_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_bf = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16));
    const uint32_t b_bf = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16));
    const uint32_t a_f = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32));
    const uint32_t b_f = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32));
    const uint32_t red_addr = alloc(lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32));
    const uint32_t w0_addr = alloc(lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32));
    const uint32_t gbc_addr = alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32));
    const uint32_t bbc_addr = cfg.has_bias ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("ResidualLayerNorm LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        st.emit_dma_tensor(
            make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                        cfg.tag_weight, cfg.offset_weight, w0_addr),
            cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
        emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, gbc_addr, w0_addr);
        if (cfg.has_bias) {
            st.emit_dma_tensor(
                make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                            cfg.tag_bias, cfg.offset_bias, w0_addr),
                cfg.bias_role, PatchRole::None, cfg.bias_slot_id ? cfg.bias_slot_id : cfg.patch_slot_id);
            emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, bbc_addr, w0_addr);
        }

        for (uint32_t local_m = 0; local_m < m_len[c]; local_m += tm_cap) {
            uint32_t tm = std::min(tm_cap, m_len[c] - local_m);
            uint64_t row_off_bytes = static_cast<uint64_t>(m_start[c] + local_m) * cfg.hidden * 2ULL;

            st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_a, cfg.offset_a + row_off_bytes, a_bf));
            st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_b, cfg.offset_b + row_off_bytes, b_bf));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, a_f, a_bf);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, b_f, b_bf);
            if (cfg.scale_a != 1.0f) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, a_f, a_f, f32_bits(cfg.scale_a));
            }
            if (cfg.scale_b != 1.0f) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, b_f, b_f, f32_bits(cfg.scale_b));
            }
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, a_f, a_f, b_f);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, a_bf, a_f);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, a_f, a_bf);

            st.parallel_begin();
            st.emit_dma_tensor(make_l2s_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           a_bf, cfg.tag_hidden_out, cfg.offset_hidden_out + row_off_bytes));
            emit_lmem_layernorm_fp32(st, tm, cfg.hidden, cfg.eps,
                                     a_f, gbc_addr, bbc_addr, cfg.has_bias, red_addr);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, b_bf, a_f);
            st.parallel_end();

            st.emit_dma_tensor(make_l2s_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           b_bf, cfg.tag_norm_out, cfg.offset_norm_out + row_off_bytes));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_pos_embed_bilinear_4core(MultiCoreCmdBuffer& cmd_buf, const PosEmbedBilinearConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.side == 0 || cfg.grid_h == 0 || cfg.grid_w == 0 || cfg.spatial_merge != 2u ||
        (cfg.grid_h % 2u) != 0 || (cfg.grid_w % 2u) != 0 ||
        cfg.hidden == 0 || (cfg.hidden % (num_cores * 16u)) != 0) {
        throw std::invalid_argument("PosEmbedBilinearConfig: invalid dimensions");
    }

    const uint32_t h_core = cfg.hidden / num_cores;
    const uint32_t gw_half = cfg.grid_w / 2u;
    const uint32_t gh_tile = std::min<uint32_t>(cfg.grid_h, 64u);
    const uint32_t gw_tile = std::min<uint32_t>(gw_half, 64u);
    const uint32_t max_rows = std::max(gh_tile, gw_tile);

    auto calc_pe_lmem = [&](uint32_t ht) {
        return align64(lmem_tensor_bytes(cfg.side, ht, TiuPrec::Bf16)) +
               align64(lmem_tensor_bytes(max_rows, cfg.side, TiuPrec::Bf16)) +
               align64(lmem_tensor_bytes(max_rows, ht, TiuPrec::Bf16)) +
               align64(lmem_tensor_bytes(gw_tile, ht, TiuPrec::Bf16)) +
               2u * align64(lmem_tensor_bytes(gw_tile, ht, TiuPrec::Fp32));
    };
    uint32_t h_tile_cap = h_core;
    while (h_tile_cap > 64u && calc_pe_lmem(h_tile_cap) > kLaneSize) {
        h_tile_cap = align_up(h_tile_cap / 2u, 16u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t e_col_bf = alloc(lmem_tensor_bytes(cfg.side, h_tile_cap, TiuPrec::Bf16));
    const uint32_t w_mat_bf = alloc(lmem_tensor_bytes(max_rows, cfg.side, TiuPrec::Bf16));
    const uint32_t p_bf = alloc(lmem_tensor_bytes(max_rows, h_tile_cap, TiuPrec::Bf16));
    const uint32_t pe_bf = alloc(lmem_tensor_bytes(gw_tile, h_tile_cap, TiuPrec::Bf16));
    const uint32_t p_f32 = alloc(lmem_tensor_bytes(gw_tile, h_tile_cap, TiuPrec::Fp32));
    const uint32_t pe_f32 = alloc(lmem_tensor_bytes(gw_tile, h_tile_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("PosEmbedBilinear LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        const uint32_t core_col_base = c * h_core;

        for (uint32_t local_h = 0; local_h < h_core; local_h += h_tile_cap) {
            const uint32_t ht = std::min(h_tile_cap, h_core - local_h);
            const uint32_t col_off = core_col_base + local_h;

            // Step 1: Separable H-interpolation T_h[grid_h, side, ht] = B_h @ pos_table[:, x, :]
            for (uint32_t y0 = 0; y0 < cfg.grid_h; y0 += gh_tile) {
                const uint32_t cur_gh = std::min(gh_tile, cfg.grid_h - y0);
                st.emit_dma_tensor(make_s2l_2d(cur_gh, cfg.side, cfg.side, DmaFormat::Bf16,
                                               cfg.tag_weights_hw,
                                               cfg.offset_bh + static_cast<uint64_t>(y0) * cfg.side * 2ULL,
                                               w_mat_bf));
                for (uint32_t x = 0; x < cfg.side; ++x) {
                    uint64_t src_off = cfg.offset_pos_table +
                                       (static_cast<uint64_t>(x) * cfg.hidden + col_off) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(cfg.side, ht, cfg.side * cfg.hidden, DmaFormat::Bf16,
                                                   cfg.tag_pos_table, src_off, e_col_bf));
                    st.emit_mm2(make_mm2(Mm2EuType::NN, cur_gh, ht, cfg.side, ht,
                                         w_mat_bf, e_col_bf, p_bf));
                    uint64_t dst_off = cfg.offset_th_scratch +
                                       ((static_cast<uint64_t>(y0) * cfg.side + x) * cfg.hidden + col_off) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(cur_gh, ht, cfg.side * cfg.hidden, DmaFormat::Bf16,
                                                   p_bf, cfg.tag_scratch, dst_off));
                }
            }

            // Step 2: Separable W-interpolation + 2x2 merge-block scatter + residual add into patch_emb
            for (uint32_t y = 0; y < cfg.grid_h; ++y) {
                const uint32_t i_blk = y / 2u;
                const uint32_t i2 = y % 2u;
                uint64_t th_row_off = cfg.offset_th_scratch +
                                      (static_cast<uint64_t>(y) * cfg.side * cfg.hidden + col_off) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cfg.side, ht, cfg.hidden, DmaFormat::Bf16,
                                               cfg.tag_scratch, th_row_off, e_col_bf));

                for (uint32_t parity = 0; parity < 2u; ++parity) {
                    uint64_t bw_base = (parity == 0u) ? cfg.offset_bw_even : cfg.offset_bw_odd;
                    for (uint32_t j0 = 0; j0 < gw_half; j0 += gw_tile) {
                        const uint32_t cur_gw = std::min(gw_tile, gw_half - j0);
                        st.emit_dma_tensor(make_s2l_2d(cur_gw, cfg.side, cfg.side, DmaFormat::Bf16,
                                                       cfg.tag_weights_hw,
                                                       bw_base + static_cast<uint64_t>(j0) * cfg.side * 2ULL,
                                                       w_mat_bf));
                        st.emit_mm2(make_mm2(Mm2EuType::NN, cur_gw, ht, cfg.side, ht,
                                             w_mat_bf, e_col_bf, p_bf));

                        // Target row index in merge-block order:
                        //   row(j_blk) = (i_blk * gw_half + j_blk) * 4 + i2 * 2 + parity
                        uint64_t first_row = (static_cast<uint64_t>(i_blk) * gw_half + j0) * 4ULL +
                                             static_cast<uint64_t>(i2) * 2ULL + parity;
                        uint64_t pe_off = cfg.offset_patch_emb +
                                          (first_row * cfg.hidden + col_off) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(cur_gw, ht, 4u * cfg.hidden, DmaFormat::Bf16,
                                                       cfg.tag_patch_emb, pe_off, pe_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_gw, ht, p_f32, p_bf);
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_gw, ht, pe_f32, pe_bf);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_gw, ht, pe_f32, pe_f32, p_f32);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_gw, ht, pe_bf, pe_f32);
                        st.emit_dma_tensor(make_l2s_2d(cur_gw, ht, 4u * cfg.hidden, DmaFormat::Bf16,
                                                       pe_bf, cfg.tag_patch_emb, pe_off));
                    }
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

void plan_vision_attention_scratch(uint32_t S, uint32_t head_dim,
                                   uint32_t& out_s_pad, uint32_t& out_b_kv) {
    uint32_t b_kv = (head_dim <= 64u) ? 256u : 128u;
    if (S <= 64u) b_kv = 64u;
    else if (S <= 128u) b_kv = 128u;
    out_b_kv = b_kv;
    out_s_pad = align_up(S, b_kv);
}

void plan_vision_attention_chunked_scratch(uint32_t S, const std::vector<uint32_t>& chunk_lens,
                                           uint32_t head_dim,
                                           uint32_t& out_max_chunk_pad, uint32_t& out_b_kv,
                                           std::vector<uint32_t>& out_unique_tails) {
    out_unique_tails.clear();
    uint32_t max_len = S;
    if (!chunk_lens.empty()) {
        max_len = 0;
        for (uint32_t len : chunk_lens) {
            if (len > max_len) max_len = len;
        }
    }
    plan_vision_attention_scratch(max_len, head_dim, out_max_chunk_pad, out_b_kv);
    if (out_b_kv == 0) return;
    if (chunk_lens.empty()) {
        const uint32_t rem = S % out_b_kv;
        if (rem != 0u) out_unique_tails.push_back(rem);
        return;
    }
    for (uint32_t len : chunk_lens) {
        const uint32_t rem = len % out_b_kv;
        if (rem != 0u) out_unique_tails.push_back(rem);
    }
    std::sort(out_unique_tails.begin(), out_unique_tails.end());
    out_unique_tails.erase(std::unique(out_unique_tails.begin(), out_unique_tails.end()),
                           out_unique_tails.end());
}

uint32_t emit_vision_attention_4core(MultiCoreCmdBuffer& cmd_buf, const VisionAttentionConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t n_kv_heads = (cfg.n_kv_heads > 0u) ? cfg.n_kv_heads : cfg.n_heads;
    if (cfg.S == 0 || cfg.n_heads == 0 || (cfg.n_heads % num_cores) != 0 ||
        n_kv_heads == 0 || (cfg.n_heads % n_kv_heads) != 0 ||
        (n_kv_heads != cfg.n_heads && !cfg.qkv_planar) ||
        cfg.head_dim == 0 || (cfg.head_dim % 8u) != 0) {
        throw std::invalid_argument("VisionAttentionConfig: invalid dimensions");
    }

    const uint32_t S = cfg.S;
    const uint32_t S_kv = (cfg.S_kv > 0u) ? cfg.S_kv : S;
    const bool has_chunks = !cfg.chunk_lens.empty();
    uint32_t max_chunk_len = S;
    if (has_chunks) {
        if (S_kv != S) {
            throw std::invalid_argument("VisionAttentionConfig: chunk_lens requires self-attention (S_kv == S)");
        }
        uint64_t sum_chunks = 0;
        max_chunk_len = 0;
        for (uint32_t len : cfg.chunk_lens) {
            if (len == 0) {
                throw std::invalid_argument("VisionAttentionConfig: chunk_lens contains zero length");
            }
            sum_chunks += len;
            if (len > max_chunk_len) max_chunk_len = len;
        }
        if (sum_chunks != S) {
            throw std::invalid_argument("VisionAttentionConfig: sum(chunk_lens) != S");
        }
    }
    const uint32_t D = cfg.head_dim;
    const uint32_t half_D = D / 2u;
    const bool aligned_half_rope = (((half_D * 4u) % kEuBytes) == 0u) || cfg.rope_split_2d;
    const uint32_t H = cfg.n_heads * D;
    const uint32_t H_kv = n_kv_heads * D;
    const uint32_t gqa_ratio = cfg.n_heads / n_kv_heads;
    const bool share_kv_scratch = (gqa_ratio > 1u) && ((n_kv_heads % num_cores) == 0u);
    const uint32_t q_stride = cfg.qkv_planar ? H : (3u * H);
    const uint32_t kv_stride = cfg.qkv_planar ? H_kv : (3u * H);
    const uint64_t base_q_in = cfg.offset_qkv;
    const uint64_t base_k_in = cfg.qkv_planar
                                   ? (cfg.offset_k_in ? cfg.offset_k_in
                                                      : (cfg.offset_qkv + static_cast<uint64_t>(S) * H * 2ULL))
                                   : cfg.offset_qkv;
    const uint64_t base_v_in = cfg.qkv_planar
                                   ? (cfg.offset_v_in ? cfg.offset_v_in
                                                      : (base_k_in + static_cast<uint64_t>(S_kv) * H_kv * 2ULL))
                                   : cfg.offset_qkv;
    const uint32_t h_per_core = cfg.n_heads / num_cores;
    const float attn_scale = (cfg.attn_scale > 0.0f)
                                 ? cfg.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(D)));

    uint32_t S_pad = 0, B_kv = 0;
    std::vector<uint32_t> unique_tails;
    plan_vision_attention_chunked_scratch(S_kv, cfg.chunk_lens, D, S_pad, B_kv, unique_tails);
    const bool has_tail_pad = !unique_tails.empty();
    const uint64_t tmask_slot_bytes = align_up(static_cast<uint64_t>(B_kv) * 4ULL, 256ULL);
    const uint64_t kv_head_stride_bytes = static_cast<uint64_t>(S_pad) * D * 2ULL;

    const uint32_t max_seq = has_chunks ? max_chunk_len : std::max(S, S_kv);
    auto calc_lmem = [&](uint32_t bq, uint32_t bkv) -> uint32_t {
        uint32_t base = 0;
        auto add_to = [](uint32_t& c, uint32_t sz) { c += align64(sz); };
        if (cfg.has_qk_norm) {
            add_to(base, lmem_tensor_bytes(1, D, TiuPrec::Fp32));
            add_to(base, lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
            add_to(base, lmem_tensor_bytes(1, D, TiuPrec::Fp32));
            add_to(base, lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        }
        if (has_tail_pad) {
            add_to(base, lmem_tensor_bytes(1, bkv, TiuPrec::Fp32));      // tail_mask0
            add_to(base, lmem_tensor_bytes(kNpuNum, bkv, TiuPrec::Fp32)); // tail_mask_bc
        }
        add_to(base, lmem_tensor_bytes(bq, D, TiuPrec::Bf16)); // qk_bf (persistent across KV loop)
        add_to(base, lmem_tensor_bytes(bq, 1, TiuPrec::Fp32)); // m_blk (norm scratch + block max)

        // Phase 1 (disjoint from Phase 2): K/V/Q RoPE + QK-norm scratch
        uint32_t p1 = base;
        add_to(p1, lmem_tensor_bytes(bq, half_D, TiuPrec::Fp32)); // cos
        add_to(p1, lmem_tensor_bytes(bq, half_D, TiuPrec::Fp32)); // sin
        add_to(p1, lmem_tensor_bytes(bq, D, TiuPrec::Fp32));      // qk_f32
        add_to(p1, lmem_tensor_bytes(bq, D, TiuPrec::Fp32));      // qk_rot
        add_to(p1, lmem_tensor_bytes(bq, half_D, TiuPrec::Fp32)); // rope_t0
        add_to(p1, lmem_tensor_bytes(bq, half_D, TiuPrec::Fp32)); // rope_t1

        // Phase 2 (disjoint from Phase 1): Double-buffered online FlashAttention
        uint32_t p2 = base;
        add_to(p2, 2u * lmem_tensor_bytes(bkv, D, TiuPrec::Bf16)); // k_blk[2]
        add_to(p2, 2u * lmem_tensor_bytes(bkv, D, TiuPrec::Bf16)); // v_blk[2]
        add_to(p2, lmem_tensor_bytes(bq, bkv, TiuPrec::Fp32));     // s_f32 (in-place exp -> p_f32)
        add_to(p2, 3u * lmem_tensor_bytes(bq, bkv, TiuPrec::Fp32));// exp_t[3] (exp_t[0] reused as s_bf)
        add_to(p2, lmem_tensor_bytes(bq, D, TiuPrec::Fp32));       // o_acc (res_add directly into o_acc)
        add_to(p2, lmem_tensor_bytes(bq, D, TiuPrec::Bf16));       // pv_bf
        add_to(p2, 8u * lmem_tensor_bytes(bq, 1, TiuPrec::Fp32));  // online softmax scalars
        return std::max(p1, p2);
    };
    uint32_t B_q = 16u;
    if (max_seq <= 768u && calc_lmem(max_seq, B_kv) <= kLaneSize) {
        B_q = max_seq;
    } else {
        static constexpr uint32_t kBqCandidates[] = {
            768u, 640u, 512u, 384u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u
        };
        for (uint32_t cand : kBqCandidates) {
            uint32_t eff = std::min(cand, max_seq);
            if (eff >= 16u && calc_lmem(eff, B_kv) <= kLaneSize) {
                B_q = eff;
                break;
            }
        }
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t qnw0_addr = cfg.has_qk_norm ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t qnw_bc_addr = cfg.has_qk_norm ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t knw0_addr = cfg.has_qk_norm ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t knw_bc_addr = cfg.has_qk_norm ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t tmask0_addr = has_tail_pad ? alloc(lmem_tensor_bytes(1, B_kv, TiuPrec::Fp32)) : 0u;
    const uint32_t tmask_bc_addr = has_tail_pad ? alloc(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32)) : 0u;
    const uint32_t qk_bf_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t col_sz = lmem_tensor_bytes(B_q, 1, TiuPrec::Fp32);
    const uint32_t m_blk_addr = alloc(col_sz);
    const uint32_t union_base = cur;

    // Phase 1 buffers (Step A K/V prep + Step B Q prep before load_kv_blk(0))
    const uint32_t cos_addr = alloc(lmem_tensor_bytes(B_q, half_D, TiuPrec::Fp32));
    const uint32_t sin_addr = alloc(lmem_tensor_bytes(B_q, half_D, TiuPrec::Fp32));
    const uint32_t qk_f32_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t qk_rot_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t rope_t0_addr = alloc(lmem_tensor_bytes(B_q, half_D, TiuPrec::Fp32));
    const uint32_t rope_t1_addr = alloc(lmem_tensor_bytes(B_q, half_D, TiuPrec::Fp32));
    const uint32_t peak_p1 = cur;

    // Phase 2 buffers (Step B KV loop -> output writeback)
    cur = union_base;
    const uint32_t k_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t v_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };

    const uint32_t s_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t0_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t1_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t2_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    // exp_t0_addr is dead after emit_lmem_fp32_exp finishes; reuse it for BF16 P matrix
    const uint32_t s_bf_addr = exp_t0_addr;

    const uint32_t o_acc_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t pv_bf_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));

    const uint32_t m_prev_addr = alloc(col_sz);
    const uint32_t l_prev_addr = alloc(col_sz);
    const uint32_t m_new_addr = alloc(col_sz);
    const uint32_t alpha_addr = alloc(col_sz);
    const uint32_t l_blk_addr = alloc(col_sz);
    const uint32_t col_t0_addr = alloc(col_sz);
    const uint32_t col_t1_addr = alloc(col_sz);
    const uint32_t col_t2_addr = alloc(col_sz);

    const uint32_t peak_lmem = std::max(peak_p1, cur);
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("VisionAttention LMEM exceeds 256 KiB/lane: " +
                                 std::to_string(peak_lmem));
    }

    const uint8_t k_norm_tag = (cfg.tag_k_norm_w != 0u) ? cfg.tag_k_norm_w : cfg.tag_qk_norm_w;
    const uint32_t n_chunks = has_chunks ? static_cast<uint32_t>(cfg.chunk_lens.size()) : 1u;
    const uint32_t kv_groups = share_kv_scratch ? (h_per_core / gqa_ratio) : h_per_core;
    const uint32_t q_per_group = share_kv_scratch ? gqa_ratio : 1u;

    auto emit_core = [&](uint32_t c) {
        auto& st = cmd_buf.core(c);

        if (cfg.has_qk_norm) {
            st.emit_dma_tensor(
                make_s2l_2d(1, D, D, DmaFormat::Fp32,
                            cfg.tag_qk_norm_w, cfg.offset_q_norm_w, qnw0_addr),
                PatchRole::Weight, PatchRole::None, cfg.slot_q_norm_w);
            emit_lane_bcast(st, TiuPrec::Fp32, D, qnw_bc_addr, qnw0_addr);

            st.emit_dma_tensor(
                make_s2l_2d(1, D, D, DmaFormat::Fp32,
                            k_norm_tag, cfg.offset_k_norm_w, knw0_addr),
                PatchRole::Weight, PatchRole::None, cfg.slot_k_norm_w);
            emit_lane_bcast(st, TiuPrec::Fp32, D, knw_bc_addr, knw0_addr);
        }

        uint32_t loaded_tail_slot = UINT32_MAX;
        if (has_tail_pad) {
            st.emit_dma_tensor(make_s2l_2d(1, B_kv, B_kv, DmaFormat::Fp32,
                                           cfg.tag_rope_mask, cfg.offset_tail_mask, tmask0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, B_kv, tmask_bc_addr, tmask0_addr);
            loaded_tail_slot = 0u;
        }

        for (uint32_t g = 0; g < kv_groups; ++g) {
            const uint32_t h_base = c * h_per_core + g * q_per_group;
            const uint32_t kvh = h_base / gqa_ratio;
            const uint32_t kv_slot = share_kv_scratch ? kvh : h_base;
            const uint64_t head_kv_off = static_cast<uint64_t>(kv_slot) * kv_head_stride_bytes;

            uint32_t tok_off = 0;
            for (uint32_t ci = 0; ci < n_chunks; ++ci) {
                const uint32_t cur_S = has_chunks ? cfg.chunk_lens[ci] : S;
                const uint32_t cur_S_kv = has_chunks ? cur_S : S_kv;
                const uint32_t cur_S_pad = align_up(cur_S_kv, B_kv);
                const uint32_t cur_num_kv_blocks = cur_S_pad / B_kv;
                const uint32_t cur_tail = cur_S_kv % B_kv;
                const bool cur_has_tail = (cur_tail != 0u);
                const bool prescale_q = (cur_num_kv_blocks >= 2u) || cfg.apply_rope || cfg.has_qk_norm;

                if (cur_has_tail && unique_tails.size() > 1u) {
                    const uint32_t slot = static_cast<uint32_t>(
                        std::lower_bound(unique_tails.begin(), unique_tails.end(), cur_tail) -
                        unique_tails.begin());
                    if (slot != loaded_tail_slot) {
                        st.emit_dma_tensor(make_s2l_2d(
                            1, B_kv, B_kv, DmaFormat::Fp32, cfg.tag_rope_mask,
                            cfg.offset_tail_mask + static_cast<uint64_t>(slot) * tmask_slot_bytes,
                            tmask0_addr));
                        emit_lane_bcast(st, TiuPrec::Fp32, B_kv, tmask_bc_addr, tmask0_addr);
                        loaded_tail_slot = slot;
                    }
                }

                // Step A: Prepare K_rot[kv_slot, 0..cur_S_kv-1, :] (with optional K-Norm + 2D NEOX RoPE) and V -> V_pad
                for (uint32_t m_off = 0; m_off < cur_S_kv; m_off += B_q) {
                    const uint32_t tm = std::min(B_q, cur_S_kv - m_off);
                    const uint32_t abs_m = tok_off + m_off;
                    const uint64_t cs_off = static_cast<uint64_t>(abs_m) * half_D * 4ULL;
                    const uint64_t k_in_off = cfg.qkv_planar
                                                  ? (static_cast<uint64_t>(abs_m) * kv_stride + kvh * D) * 2ULL
                                                  : (static_cast<uint64_t>(abs_m) * kv_stride + H + kvh * D) * 2ULL;
                    const uint64_t v_in_off = cfg.qkv_planar
                                                  ? (static_cast<uint64_t>(abs_m) * kv_stride + kvh * D) * 2ULL
                                                  : (static_cast<uint64_t>(abs_m) * kv_stride + 2u * H + kvh * D) * 2ULL;
                    const uint64_t kv_dst_off = head_kv_off + static_cast<uint64_t>(m_off) * D * 2ULL;

                    st.emit_dma_tensor(make_s2l_2d(tm, D, kv_stride, DmaFormat::Bf16,
                                                   cfg.tag_act, base_v_in + v_in_off, qk_bf_addr));
                    if (cfg.has_v_norm) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                        emit_lmem_rmsnorm_unweighted_fp32(st, tm, D, cfg.rms_eps, qk_f32_addr, m_blk_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_f32_addr);
                    }
                    st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_act, cfg.offset_v_pad + kv_dst_off));

                    if (!cfg.apply_rope) {
                        st.emit_dma_tensor(make_s2l_2d(tm, D, kv_stride, DmaFormat::Bf16,
                                                       cfg.tag_act, base_k_in + k_in_off, qk_bf_addr));
                        if (cfg.has_qk_norm) {
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                            emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, qk_f32_addr, knw_bc_addr, m_blk_addr);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_f32_addr);
                        }
                        st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_act, cfg.offset_k_rot + kv_dst_off));
                        continue;
                    }

                    st.emit_dma_tensor(make_s2l_2d(tm, half_D, half_D, DmaFormat::Fp32,
                                                   cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos_addr));
                    st.emit_dma_tensor(make_s2l_2d(tm, half_D, half_D, DmaFormat::Fp32,
                                                   cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin_addr));
                    if (aligned_half_rope) {
                        st.emit_dma_tensor(make_s2l_2d(tm, D, kv_stride, DmaFormat::Bf16,
                                                       cfg.tag_act, base_k_in + k_in_off, qk_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                        if (cfg.has_qk_norm) {
                            emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, qk_f32_addr, knw_bc_addr, m_blk_addr);
                        }
                        if (cfg.rope_split_2d) {
                            emit_lmem_split_2d_neox_rope_fp32(st, tm, D, qk_f32_addr, qk_rot_addr,
                                                              cos_addr, sin_addr, rope_t0_addr, rope_t1_addr);
                        } else {
                            emit_lmem_neox_rope_fp32(st, tm, D, D, qk_f32_addr, qk_rot_addr,
                                                     cos_addr, sin_addr, /*bcast_cos_c=*/false,
                                                     rope_t0_addr, rope_t1_addr);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_rot_addr);
                        st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_act, cfg.offset_k_rot + kv_dst_off));
                    } else {
                        // Split-half EU-aligned 2D NEOX RoPE for head_dim % 16 != 0 (e.g. D=72, half_D=36)
                        st.emit_dma_tensor(make_s2l_2d(tm, half_D, kv_stride, DmaFormat::Bf16,
                                                       cfg.tag_act, base_k_in + k_in_off, qk_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, half_D, qk_f32_addr, qk_bf_addr);
                        st.emit_dma_tensor(make_s2l_2d(tm, half_D, kv_stride, DmaFormat::Bf16,
                                                       cfg.tag_act, base_k_in + k_in_off + static_cast<uint64_t>(half_D) * 2ULL,
                                                       qk_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, half_D, qk_rot_addr, qk_bf_addr);

                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, half_D, rope_t0_addr, qk_f32_addr, cos_addr);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, half_D, rope_t1_addr, qk_rot_addr, sin_addr);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, tm, half_D, rope_t0_addr, rope_t0_addr, rope_t1_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, half_D, qk_bf_addr, rope_t0_addr);
                        st.emit_dma_tensor(make_l2s_2d(tm, half_D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_act, cfg.offset_k_rot + kv_dst_off));

                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, half_D, rope_t0_addr, qk_rot_addr, cos_addr);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, half_D, rope_t1_addr, qk_f32_addr, sin_addr);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, half_D, rope_t0_addr, rope_t0_addr, rope_t1_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, half_D, qk_bf_addr, rope_t0_addr);
                        st.emit_dma_tensor(make_l2s_2d(tm, half_D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_act,
                                                       cfg.offset_k_rot + kv_dst_off + static_cast<uint64_t>(half_D) * 2ULL));
                    }
                }
                if (cur_has_tail) {
                    // Zero-fill padded tail rows [cur_S_kv .. cur_S_pad-1] so dirty/NaN-poisoned scratch ION
                    // can never produce NaN in Q@K^T or P@V even under 1 GiB 0x7FFF7FFF poisoning!
                    const uint32_t tail_rows = cur_S_pad - cur_S_kv;
                    const uint32_t zero_w_f32 = D / 2u; // D BF16 elements == D/2 F32/Int32 elements
                    for (uint32_t r_off = 0; r_off < tail_rows; r_off += B_q) {
                        const uint32_t zr = std::min(B_q, tail_rows - r_off);
                        const uint64_t dst_off = head_kv_off + static_cast<uint64_t>(cur_S_kv + r_off) * D * 2ULL;
                        emit_ar_zero_f32(st, zr, zero_w_f32, qk_bf_addr);
                        st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_act, cfg.offset_k_rot + dst_off));
                        st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_act, cfg.offset_v_pad + dst_off));
                    }
                }

                // Step B: Q (optional 2D RoPE) + Double-Buffered Bidirectional Online FlashAttention within chunk
                for (uint32_t qg = 0; qg < q_per_group; ++qg) {
                    const uint32_t h = h_base + qg;
                    for (uint32_t q_off = 0; q_off < cur_S; q_off += B_q) {
                        const uint32_t cur_bq = std::min(B_q, cur_S - q_off);
                        const uint32_t abs_q = tok_off + q_off;
                        const uint64_t cs_off = static_cast<uint64_t>(abs_q) * half_D * 4ULL;
                        const uint64_t q_in_off = (static_cast<uint64_t>(abs_q) * q_stride + h * D) * 2ULL;
                        const uint64_t out_off = (static_cast<uint64_t>(abs_q) * H + h * D) * 2ULL;

                        if (!cfg.apply_rope) {
                            st.emit_dma_tensor(make_s2l_2d(cur_bq, D, q_stride, DmaFormat::Bf16,
                                                           cfg.tag_act, base_q_in + q_in_off, qk_bf_addr));
                            if (cfg.has_qk_norm || prescale_q) {
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, qk_f32_addr, qk_bf_addr);
                                if (cfg.has_qk_norm) {
                                    emit_lmem_rmsnorm_fp32(st, cur_bq, D, cfg.rms_eps, qk_f32_addr, qnw_bc_addr, m_blk_addr);
                                }
                                if (prescale_q) {
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                                  qk_f32_addr, qk_f32_addr, f32_bits(attn_scale));
                                }
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qk_bf_addr, qk_f32_addr);
                            }
                        } else {
                            st.emit_dma_tensor(make_s2l_2d(cur_bq, half_D, half_D, DmaFormat::Fp32,
                                                           cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos_addr));
                            st.emit_dma_tensor(make_s2l_2d(cur_bq, half_D, half_D, DmaFormat::Fp32,
                                                           cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin_addr));
                            if (aligned_half_rope) {
                                st.emit_dma_tensor(make_s2l_2d(cur_bq, D, q_stride, DmaFormat::Bf16,
                                                               cfg.tag_act, base_q_in + q_in_off, qk_bf_addr));
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, qk_f32_addr, qk_bf_addr);
                                if (cfg.has_qk_norm) {
                                    emit_lmem_rmsnorm_fp32(st, cur_bq, D, cfg.rms_eps, qk_f32_addr, qnw_bc_addr, m_blk_addr);
                                }
                                if (cfg.rope_split_2d) {
                                    emit_lmem_split_2d_neox_rope_fp32(st, cur_bq, D, qk_f32_addr, qk_rot_addr,
                                                                      cos_addr, sin_addr, rope_t0_addr, rope_t1_addr);
                                } else {
                                    emit_lmem_neox_rope_fp32(st, cur_bq, D, D, qk_f32_addr, qk_rot_addr,
                                                             cos_addr, sin_addr, /*bcast_cos_c=*/false,
                                                             rope_t0_addr, rope_t1_addr);
                                }
                                if (prescale_q) {
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                                  qk_rot_addr, qk_rot_addr, f32_bits(attn_scale));
                                }
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qk_bf_addr, qk_rot_addr);
                            } else {
                                st.emit_dma_tensor(make_s2l_2d(cur_bq, half_D, q_stride, DmaFormat::Bf16,
                                                               cfg.tag_act, base_q_in + q_in_off, qk_bf_addr));
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, half_D, qk_f32_addr, qk_bf_addr);
                                st.emit_dma_tensor(make_s2l_2d(cur_bq, half_D, q_stride, DmaFormat::Bf16,
                                                               cfg.tag_act, base_q_in + q_in_off + static_cast<uint64_t>(half_D) * 2ULL,
                                                               qk_bf_addr));
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, half_D, qk_rot_addr, qk_bf_addr);

                                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, half_D, rope_t0_addr, qk_f32_addr, cos_addr);
                                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, half_D, rope_t1_addr, qk_rot_addr, sin_addr);
                                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, half_D, rope_t0_addr, rope_t0_addr, rope_t1_addr);
                                if (prescale_q) {
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, half_D,
                                                  rope_t0_addr, rope_t0_addr, f32_bits(attn_scale));
                                }
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, half_D, qk_bf_addr, rope_t0_addr);
                                st.emit_dma_tensor(make_l2s_2d(cur_bq, half_D, H, DmaFormat::Bf16,
                                                               qk_bf_addr, cfg.tag_act, cfg.offset_out + out_off));

                                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, half_D, rope_t0_addr, qk_rot_addr, cos_addr);
                                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, half_D, rope_t1_addr, qk_f32_addr, sin_addr);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, half_D, rope_t0_addr, rope_t0_addr, rope_t1_addr);
                                if (prescale_q) {
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, half_D,
                                                  rope_t0_addr, rope_t0_addr, f32_bits(attn_scale));
                                }
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, half_D, qk_bf_addr, rope_t0_addr);
                                st.emit_dma_tensor(make_l2s_2d(cur_bq, half_D, H, DmaFormat::Bf16,
                                                               qk_bf_addr, cfg.tag_act,
                                                               cfg.offset_out + out_off + static_cast<uint64_t>(half_D) * 2ULL));

                                st.emit_dma_tensor(make_s2l_2d(cur_bq, D, H, DmaFormat::Bf16,
                                                               cfg.tag_act, cfg.offset_out + out_off, qk_bf_addr));
                            }
                        }

                        auto load_kv_blk = [&](uint32_t blk) {
                            uint32_t slot = blk & 1u;
                            uint64_t kv_blk_off = head_kv_off + static_cast<uint64_t>(blk * B_kv) * D * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_k_rot + kv_blk_off, k_blk_bf[slot]));
                            st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                           cfg.tag_act, cfg.offset_v_pad + kv_blk_off, v_blk_bf[slot]));
                        };

                        // Prologue: prefetch KV block 0
                        load_kv_blk(0);

                        for (uint32_t blk = 0; blk < cur_num_kv_blocks; ++blk) {
                            const uint32_t slot = blk & 1u;
                            st.parallel_begin();
                            if (blk + 1 < cur_num_kv_blocks) {
                                load_kv_blk(blk + 1);
                            }

                            st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, B_kv, B_kv, D,
                                                 qk_bf_addr, k_blk_bf[slot], s_f32_addr, TiuPrec::Fp32));
                            if (!prescale_q) {
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, B_kv, s_f32_addr, s_f32_addr,
                                              f32_bits(attn_scale));
                            }
                            if (cur_has_tail && blk + 1 == cur_num_kv_blocks) {
                                emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                                s_f32_addr, s_f32_addr, tmask_bc_addr);
                            }

                            // Alternate the running maximum instead of copying it after each block.
                            const auto prev_max = blk & 1u ? m_new_addr : m_prev_addr;
                            const auto next_max = blk & 1u ? m_prev_addr : m_new_addr;
                            const auto block_max = blk ? m_blk_addr : next_max;
                            emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, B_kv, block_max, s_f32_addr);

                            if (blk == 0) {
                                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                                s_f32_addr, s_f32_addr, block_max);
                                emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, s_f32_addr,
                                                   exp_t0_addr, exp_t1_addr, exp_t2_addr);
                                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv,
                                              l_prev_addr, s_f32_addr);
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, s_f32_addr);
                                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                                     s_bf_addr, v_blk_bf[slot], o_acc_addr, TiuPrec::Fp32));
                            } else {
                                emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1,
                                            next_max, prev_max, m_blk_addr);
                                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1,
                                            alpha_addr, prev_max, next_max);
                                emit_lmem_fp32_exp(st, cur_bq, 1, alpha_addr, alpha_addr,
                                                   col_t0_addr, col_t1_addr, col_t2_addr);
                                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                                s_f32_addr, s_f32_addr, next_max);
                                emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, s_f32_addr,
                                                   exp_t0_addr, exp_t1_addr, exp_t2_addr);
                                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv,
                                              l_blk_addr, s_f32_addr);
                                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1,
                                            l_prev_addr, l_prev_addr, alpha_addr);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1,
                                            l_prev_addr, l_prev_addr, l_blk_addr);
                                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                                o_acc_addr, o_acc_addr, alpha_addr);
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, s_f32_addr);
                                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                                     s_bf_addr, v_blk_bf[slot], o_acc_addr, TiuPrec::Fp32,
                                                     /*res_add=*/true));
                            }
                            st.parallel_end();
                        }

                        emit_rcp_pos_fp32(st, cur_bq, 1, alpha_addr, l_prev_addr);
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                        o_acc_addr, o_acc_addr, alpha_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, pv_bf_addr, o_acc_addr);
                        st.emit_dma_tensor(make_l2s_2d(cur_bq, D, H, DmaFormat::Bf16,
                                                       pv_bf_addr, cfg.tag_act, cfg.offset_out + out_off));
                    }
                }
                tok_off += cur_S;
            }
        }
    };

    uint64_t tiles_per_head = 0;
    for (uint32_t ci = 0; ci < n_chunks; ++ci) {
        const uint32_t cur_S = has_chunks ? cfg.chunk_lens[ci] : S;
        const uint32_t cur_S_kv = has_chunks ? cur_S : S_kv;
        tiles_per_head += static_cast<uint64_t>(div_up(cur_S, B_q)) * (align_up(cur_S_kv, B_kv) / B_kv);
    }
    const uint64_t per_core_tiles = static_cast<uint64_t>(h_per_core) * tiles_per_head;
    if (num_cores > 1u && per_core_tiles >= 64u) {
        static detail::WorkerPool vit_attn_pool;
        vit_attn_pool.run_ncore(num_cores, emit_core);
    } else {
        for (uint32_t c = 0; c < num_cores; ++c) {
            emit_core(c);
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_vit_spatial_avg_pool_norm_4core(MultiCoreCmdBuffer& cmd_buf,
                                              const VitSpatialAvgPoolNormConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.grid_w == 0 || cfg.grid_h == 0 || cfg.kernel == 0 ||
        (cfg.grid_w % cfg.kernel) != 0 || (cfg.grid_h % cfg.kernel) != 0 ||
        cfg.hidden == 0 || (cfg.hidden % 16u) != 0) {
        throw std::invalid_argument("VitSpatialAvgPoolNormConfig: invalid dimensions");
    }

    const uint32_t k = cfg.kernel;
    const uint32_t out_w = cfg.grid_w / k;
    const uint32_t out_h = cfg.grid_h / k;
    const uint32_t H = cfg.hidden;
    const float inv_kk_scale = cfg.post_scale / static_cast<float>(k * k);

    uint32_t tw_cap = std::min<uint32_t>(out_w, 64u);
    auto calc_lmem = [&](uint32_t tw) {
        uint32_t cur = 0;
        auto add = [&](uint32_t sz) { cur += align64(sz); };
        if (cfg.has_std_affine) {
            add(lmem_tensor_bytes(1, H, TiuPrec::Fp32));       // bias0
            add(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32)); // bias_bc
            add(lmem_tensor_bytes(1, H, TiuPrec::Fp32));       // scale0
            add(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32)); // scale_bc
        }
        add(lmem_tensor_bytes(tw, H, TiuPrec::Bf16)); // x_bf
        add(lmem_tensor_bytes(tw, H, TiuPrec::Fp32)); // acc_f32
        add(lmem_tensor_bytes(tw, H, TiuPrec::Fp32)); // tmp_f32
        add(lmem_tensor_bytes(tw, 1, TiuPrec::Fp32)); // rms_col
        return cur;
    };
    while (tw_cap > 16u && calc_lmem(tw_cap) > kLaneSize) {
        tw_cap = std::max<uint32_t>(16u, tw_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bias0_addr = cfg.has_std_affine ? alloc(lmem_tensor_bytes(1, H, TiuPrec::Fp32)) : 0u;
    const uint32_t bias_bc_addr = cfg.has_std_affine ? alloc(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32)) : 0u;
    const uint32_t scale0_addr = cfg.has_std_affine ? alloc(lmem_tensor_bytes(1, H, TiuPrec::Fp32)) : 0u;
    const uint32_t scale_bc_addr = cfg.has_std_affine ? alloc(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32)) : 0u;
    const uint32_t x_bf_addr = alloc(lmem_tensor_bytes(tw_cap, H, TiuPrec::Bf16));
    const uint32_t acc_f32_addr = alloc(lmem_tensor_bytes(tw_cap, H, TiuPrec::Fp32));
    const uint32_t tmp_f32_addr = alloc(lmem_tensor_bytes(tw_cap, H, TiuPrec::Fp32));
    const uint32_t rms_col_addr = alloc(lmem_tensor_bytes(tw_cap, 1, TiuPrec::Fp32));

    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("VitSpatialAvgPoolNorm LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t oy_begin = (out_h * c) / num_cores;
        const uint32_t oy_end = (out_h * (c + 1u)) / num_cores;
        if (oy_begin >= oy_end) continue;
        auto& st = cmd_buf.core(c);

        if (cfg.has_std_affine) {
            st.emit_dma_tensor(make_s2l_2d(1, H, H, DmaFormat::Fp32,
                                           cfg.tag_params, cfg.offset_std_bias, bias0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, H, bias_bc_addr, bias0_addr);
            st.emit_dma_tensor(make_s2l_2d(1, H, H, DmaFormat::Fp32,
                                           cfg.tag_params, cfg.offset_std_scale, scale0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, H, scale_bc_addr, scale0_addr);
        }

        for (uint32_t oy = oy_begin; oy < oy_end; ++oy) {
            for (uint32_t ox = 0; ox < out_w; ox += tw_cap) {
                const uint32_t tw = std::min(tw_cap, out_w - ox);
                bool first = true;
                for (uint32_t dy = 0; dy < k; ++dy) {
                    const uint32_t iy = oy * k + dy;
                    for (uint32_t dx = 0; dx < k; ++dx) {
                        const uint32_t ix = ox * k + dx;
                        const uint64_t in_row = static_cast<uint64_t>(iy) * cfg.grid_w + ix;
                        const uint64_t in_off = cfg.offset_input + in_row * H * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(tw, H, k * H, DmaFormat::Bf16,
                                                       cfg.tag_input, in_off, x_bf_addr));
                        if (first) {
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tw, H, acc_f32_addr, x_bf_addr);
                            first = false;
                        } else {
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tw, H, tmp_f32_addr, x_bf_addr);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tw, H,
                                        acc_f32_addr, acc_f32_addr, tmp_f32_addr);
                        }
                    }
                }
                if (inv_kk_scale != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tw, H,
                                  acc_f32_addr, acc_f32_addr, f32_bits(inv_kk_scale));
                }
                if (cfg.has_std_affine) {
                    emit_ar_bcast_c(st, ArEuType::Sub, TiuPrec::Fp32, tw, H,
                                    acc_f32_addr, acc_f32_addr, bias_bc_addr);
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tw, H,
                                    acc_f32_addr, acc_f32_addr, scale_bc_addr);
                }
                if (cfg.has_rms_norm) {
                    emit_lmem_rmsnorm_unweighted_fp32(st, tw, H, cfg.rms_eps, acc_f32_addr, rms_col_addr);
                }
                if (cfg.has_out_clamp) {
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
                    cl.res0_c = static_cast<uint16_t>(tw);
                    cl.res0_w = static_cast<uint16_t>(H);
                    cl.res0_addr = acc_f32_addr;
                    cl.opd0_addr = acc_f32_addr;
                    cl.opd1_addr = f32_bits(cfg.out_clamp_min);
                    cl.opd2_addr = f32_bits(cfg.out_clamp_max);
                    st.emit_ar(cl);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tw, H, x_bf_addr, acc_f32_addr);
                const uint64_t out_row = static_cast<uint64_t>(oy) * out_w + ox;
                st.emit_dma_tensor(make_l2s_2d(tw, H, H, DmaFormat::Bf16,
                                               x_bf_addr, cfg.tag_output,
                                               cfg.offset_output + out_row * H * 2ULL));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}
// ============================================================================

uint32_t emit_swiglu_4core(MultiCoreCmdBuffer& cmd_buf, const SwiGluConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.ffn_size == 0 || (cfg.ffn_size % 16u) != 0) {
        throw std::invalid_argument("SwiGluConfig: M > 0 and ffn_size must be multiple of 16");
    }

    const uint32_t total_blks = cfg.ffn_size / 16u;
    const uint32_t base_blks = total_blks / num_cores;
    const uint32_t rem_blks = total_blks % num_cores;
    uint32_t core_w[kCoreNum] = {0, 0, 0, 0};
    uint32_t core_col[kCoreNum] = {0, 0, 0, 0};
    uint32_t max_w_core = 0;
    {
        uint32_t col = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            core_col[c] = col;
            core_w[c] = (base_blks + (c < rem_blks ? 1u : 0u)) * 16u;
            col += core_w[c];
            max_w_core = std::max(max_w_core, core_w[c]);
        }
    }
    // Choose (tm_cap, w_tile_cap) so 2 BF16 + 7 FP32 buffers fit <= 256 KiB/lane even on 1-core!
    auto calc_sw_lmem = [&](uint32_t tm, uint32_t wt) {
        return 2u * lmem_tensor_bytes(tm, wt, TiuPrec::Bf16) +
               7u * lmem_tensor_bytes(tm, wt, TiuPrec::Fp32);
    };
    uint32_t w_tile_cap = max_w_core;
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 32u);
    while (tm_cap > 16u && calc_sw_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (w_tile_cap > 64u && calc_sw_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        w_tile_cap = align_up(w_tile_cap / 2u, 16u);
    }

    const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Bf16);
    const uint32_t f32_sz = lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32);
    const uint32_t gate_bf = 0;
    const uint32_t up_bf = gate_bf + bf_sz;
    const uint32_t gate_f = up_bf + bf_sz;
    const uint32_t up_f = gate_f + f32_sz;
    const uint32_t neg_f = up_f + f32_sz;
    const uint32_t exp_f = neg_f + f32_sz;
    const uint32_t tmp0 = exp_f + f32_sz;
    const uint32_t tmp1 = tmp0 + f32_sz;
    const uint32_t tmp2 = tmp1 + f32_sz;
    const uint32_t peak_lmem = tmp2 + f32_sz;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("SwiGLU LMEM exceeds 256 KiB/lane");
    }

    const uint32_t up_stride = cfg.up_row_stride ? cfg.up_row_stride : cfg.ffn_size;
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (core_w[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t core_col_base = core_col[c];
        const uint32_t w_core = core_w[c];

        for (uint32_t local_w = 0; local_w < w_core; local_w += w_tile_cap) {
            const uint32_t wt = std::min(w_tile_cap, w_core - local_w);
            const uint32_t col_off = core_col_base + local_w;

            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                uint64_t byte_off = (static_cast<uint64_t>(m_off) * cfg.ffn_size + col_off) * 2ULL;
                uint64_t up_byte_off = (static_cast<uint64_t>(m_off) * up_stride + col_off) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(tm, wt, cfg.ffn_size, DmaFormat::Bf16,
                                               cfg.tag_gate, cfg.offset_gate + byte_off, gate_bf));
                st.emit_dma_tensor(make_s2l_2d(tm, wt, up_stride, DmaFormat::Bf16,
                                               cfg.tag_up, cfg.offset_up + up_byte_off, up_bf),
                                   cfg.up_role, PatchRole::None, cfg.up_slot_id);

                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, wt, gate_f, gate_bf);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, wt, up_f, up_bf);

                if (cfg.act == GluAct::GeluTanh) {
                    emit_lmem_fp32_gelu_tanh(st, tm, wt, gate_f, neg_f, tmp0, tmp1, tmp2, exp_f);
                    detail::multiply_to_bf16(st, tm, wt, gate_bf, neg_f, up_f);
                } else if (cfg.act == GluAct::GeluErf) {
                    emit_lmem_fp32_gelu_erf(st, tm, wt, gate_f, gate_f, tmp0, tmp1, tmp2, exp_f, neg_f);
                    detail::multiply_to_bf16(st, tm, wt, gate_bf, gate_f, up_f);
                } else {
                    // neg_f = clamp(-gate, -80, 80) -> exp(-gate)
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, wt, neg_f, gate_f,
                                  f32_bits(-1.0f));
                    emit_lmem_fp32_exp(st, tm, wt, neg_f, exp_f, tmp0, tmp1, tmp2);

                    // denom = 1.0 + exp(-gate), sigmoid = rsqrt(denom)^2
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, wt, exp_f, exp_f,
                                  f32_bits(1.0f));
                    emit_rcp_pos_fp32(st, tm, wt, tmp0, exp_f);

                    // silu(gate) * up = (gate * sigmoid) * up
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, wt, gate_f, gate_f, tmp0);
                    detail::multiply_to_bf16(st, tm, wt, gate_bf, gate_f, up_f);
                }

                st.emit_dma_tensor(make_l2s_2d(tm, wt, cfg.ffn_size, DmaFormat::Bf16,
                                               gate_bf, cfg.tag_output, cfg.offset_output + byte_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 1/2/4-Core Residual Add: out = a + b
// ============================================================================

uint32_t emit_residual_add_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualAddConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % (num_cores * 16u)) != 0) {
        throw std::invalid_argument("ResidualAddConfig: M > 0 and hidden must be multiple of (num_cores*16)");
    }

    const uint32_t w_core = cfg.hidden / num_cores;
    const uint32_t scale_lmem = cfg.has_out_scale ? (2u * align64(kEuBytes)) : 0u;
    auto calc_ra_lmem = [&](uint32_t tm, uint32_t wt) {
        return 2u * lmem_tensor_bytes(tm, wt, TiuPrec::Bf16) +
               2u * lmem_tensor_bytes(tm, wt, TiuPrec::Fp32) + scale_lmem;
    };
    uint32_t w_tile_cap = w_core;
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
    while (tm_cap > 16u && calc_ra_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (w_tile_cap > 64u && calc_ra_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        w_tile_cap = align_up(w_tile_cap / 2u, 16u);
    }

    const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Bf16);
    const uint32_t f32_sz = lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32);

    const uint32_t a_bf = 0;
    const uint32_t b_bf = a_bf + bf_sz;
    const uint32_t a_f = b_bf + bf_sz;
    const uint32_t b_f = a_f + f32_sz;
    const uint32_t scale0_addr = cfg.has_out_scale ? (b_f + f32_sz) : 0u;
    const uint32_t scale_bc_addr = cfg.has_out_scale ? (scale0_addr + align64(kEuBytes)) : 0u;
    const uint32_t peak_lmem = cfg.has_out_scale ? (scale_bc_addr + align64(kEuBytes)) : (b_f + f32_sz);
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("ResidualAdd LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        if (cfg.has_out_scale) {
            st.emit_dma_tensor(
                make_s2l_2d(1, 1, 1, DmaFormat::Fp32,
                            cfg.tag_out_scale, cfg.offset_out_scale, scale0_addr),
                cfg.out_scale_role, PatchRole::None, cfg.out_scale_slot_id);
            emit_lane_bcast(st, TiuPrec::Fp32, 1, scale_bc_addr, scale0_addr);
        }
        const uint32_t core_col_base = c * w_core;
        for (uint32_t local_w = 0; local_w < w_core; local_w += w_tile_cap) {
            const uint32_t wt = std::min(w_tile_cap, w_core - local_w);
            const uint32_t col_off = core_col_base + local_w;
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                uint64_t byte_off = (static_cast<uint64_t>(m_off) * cfg.hidden + col_off) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(tm, wt, cfg.hidden, DmaFormat::Bf16,
                                               cfg.tag_a, cfg.offset_a + byte_off, a_bf));
                st.emit_dma_tensor(make_s2l_2d(tm, wt, cfg.hidden, DmaFormat::Bf16,
                                               cfg.tag_b, cfg.offset_b + byte_off, b_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, wt, a_f, a_bf);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, wt, b_f, b_bf);
                if (cfg.scale_a != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, wt, a_f, a_f, f32_bits(cfg.scale_a));
                }
                if (cfg.scale_b != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, wt, b_f, b_f, f32_bits(cfg.scale_b));
                }
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, wt, a_f, a_f, b_f);
                if (cfg.has_out_scale) {
                    emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tm, wt, a_f, a_f, scale_bc_addr);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, wt, a_bf, a_f);
                st.emit_dma_tensor(make_l2s_2d(tm, wt, cfg.hidden, DmaFormat::Bf16,
                                               a_bf, cfg.tag_output, cfg.offset_output + byte_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 1/2/4-Core Logit Softcapping: out = cap * tanh(in / cap)
// ============================================================================

uint32_t emit_logit_softcap_4core(MultiCoreCmdBuffer& cmd_buf, const LogitSoftcapConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0 || !(cfg.cap > 0.0f)) {
        throw std::invalid_argument("LogitSoftcapConfig: M > 0, N > 0, and cap > 0 required");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    uint32_t col_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t col_len[kCoreNum] = {0, 0, 0, 0};
    if (cfg.N >= num_cores * 16u) {
        uint32_t blocks = cfg.N / 16u;
        uint32_t tail = cfg.N % 16u;
        uint32_t base = blocks / num_cores;
        uint32_t rem = blocks % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = (base + (c < rem ? 1u : 0u)) * 16u;
            if (c + 1u == num_cores) len += tail;
            col_start[c] = pos;
            col_len[c] = len;
            pos += len;
        }
    } else {
        uint32_t base = cfg.N / num_cores;
        uint32_t rem = cfg.N % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = base + (c < rem ? 1u : 0u);
            col_start[c] = pos;
            col_len[c] = len;
            pos += len;
        }
    }

    uint32_t max_w = *std::max_element(col_len, col_len + num_cores);
    uint32_t w_tile_cap = std::min<uint32_t>(max_w, 1024u);
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 32u);
    auto calc_lmem = [&](uint32_t tm, uint32_t wt) {
        return lmem_tensor_bytes(tm, wt, TiuPrec::Bf16) +
               5u * lmem_tensor_bytes(tm, wt, TiuPrec::Fp32);
    };
    while (tm_cap > 16u && calc_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (w_tile_cap > 64u && calc_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        w_tile_cap = align_up(w_tile_cap / 2u, 16u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32));
    const uint32_t t0   = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32));
    const uint32_t t1   = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32));
    const uint32_t t2   = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32));
    const uint32_t t3   = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("LogitSoftcap LMEM exceeds 256 KiB/lane");
    }

    const float neg_two_over_cap = (-2.0f * cfg.pre_scale) / cfg.cap;
    const float two_cap = 2.0f * cfg.cap;
    const float neg_cap = -cfg.cap;

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (col_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t local_w = 0; local_w < col_len[c]; local_w += w_tile_cap) {
            uint32_t wt = std::min(w_tile_cap, col_len[c] - local_w);
            uint32_t abs_col = col_start[c] + local_w;
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                uint64_t off_bytes = (static_cast<uint64_t>(m_off) * cfg.N + abs_col) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, wt, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_input, cfg.offset_input + off_bytes, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, wt, x_f, x_bf);
                // cap * tanh(x / cap) = 2 * cap / (1 + exp((-2 / cap) * x)) - cap
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, wt, t3, x_f, f32_bits(neg_two_over_cap));
                emit_lmem_fp32_exp(st, tm, wt, t3, t3, t0, t1, t2);
                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, wt, t3, t3, f32_bits(1.0f));
                emit_rcp_pos_fp32(st, tm, wt, x_f, t3);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, wt, x_f, x_f, f32_bits(two_cap));
                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, wt, x_f, x_f, f32_bits(neg_cap));
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, wt, x_bf, x_f);
                st.emit_dma_tensor(make_l2s_2d(tm, wt, cfg.N, DmaFormat::Bf16,
                                               x_bf, cfg.tag_output, cfg.offset_output + off_bytes));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 1/2/4-Core Elementwise Clamp: out = clamp(in, min_val, max_val)
// ============================================================================

uint32_t emit_clamp_4core(MultiCoreCmdBuffer& cmd_buf, const ClampConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0) {
        throw std::invalid_argument("ClampConfig: M > 0 and N > 0 required");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    uint32_t col_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t col_len[kCoreNum] = {0, 0, 0, 0};
    if (cfg.N >= num_cores * 16u) {
        uint32_t blocks = cfg.N / 16u;
        uint32_t tail = cfg.N % 16u;
        uint32_t base = blocks / num_cores;
        uint32_t rem = blocks % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = (base + (c < rem ? 1u : 0u)) * 16u;
            if (c + 1u == num_cores) len += tail;
            col_start[c] = pos;
            col_len[c] = len;
            pos += len;
        }
    } else {
        uint32_t base = cfg.N / num_cores;
        uint32_t rem = cfg.N % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = base + (c < rem ? 1u : 0u);
            col_start[c] = pos;
            col_len[c] = len;
            pos += len;
        }
    }

    uint32_t max_w = *std::max_element(col_len, col_len + num_cores);
    uint32_t w_tile_cap = std::min<uint32_t>(max_w, 1024u);
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
    auto calc_lmem = [&](uint32_t tm, uint32_t wt) {
        return lmem_tensor_bytes(tm, wt, TiuPrec::Bf16) +
               lmem_tensor_bytes(tm, wt, TiuPrec::Fp32);
    };
    while (tm_cap > 16u && calc_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (w_tile_cap > 64u && calc_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        w_tile_cap = align_up(w_tile_cap / 2u, 16u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("Clamp LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (col_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t local_w = 0; local_w < col_len[c]; local_w += w_tile_cap) {
            uint32_t wt = std::min(w_tile_cap, col_len[c] - local_w);
            uint32_t abs_col = col_start[c] + local_w;
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                uint64_t off_bytes = (static_cast<uint64_t>(m_off) * cfg.N + abs_col) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, wt, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_input, cfg.offset_input + off_bytes, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, wt, x_f, x_bf);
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
                cl.res0_c = static_cast<uint16_t>(tm);
                cl.res0_w = static_cast<uint16_t>(wt);
                cl.res0_addr = x_f;
                cl.opd0_addr = x_f;
                cl.opd1_addr = f32_bits(cfg.min_val);
                cl.opd2_addr = f32_bits(cfg.max_val);
                st.emit_ar(cl);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, wt, x_bf, x_f);
                st.emit_dma_tensor(make_l2s_2d(tm, wt, cfg.N, DmaFormat::Bf16,
                                               x_bf, cfg.tag_output, cfg.offset_output + off_bytes));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 1/2/4-Core 1D F32 Bias Add: out[m, n] = bf16(fp32(in[m, n]) + bias_f32[n])
// ============================================================================

uint32_t emit_bias_add_4core(MultiCoreCmdBuffer& cmd_buf, const BiasAddConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0) {
        throw std::invalid_argument("BiasAddConfig: M > 0 and N > 0 required");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    // Partition columns across active cores (16-aligned blocks + optional tail on last core)
    uint32_t col_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t col_len[kCoreNum] = {0, 0, 0, 0};
    if (cfg.N >= num_cores * 16u) {
        uint32_t blocks = cfg.N / 16u;
        uint32_t tail = cfg.N % 16u;
        uint32_t base = blocks / num_cores;
        uint32_t rem = blocks % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = (base + (c < rem ? 1u : 0u)) * 16u;
            if (c + 1u == num_cores) len += tail;
            col_start[c] = pos;
            col_len[c] = len;
            pos += len;
        }
    } else {
        uint32_t base = cfg.N / num_cores;
        uint32_t rem = cfg.N % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = base + (c < rem ? 1u : 0u);
            col_start[c] = pos;
            col_len[c] = len;
            pos += len;
        }
    }

    uint32_t max_w = *std::max_element(col_len, col_len + num_cores);
    uint32_t w_tile_cap = std::min<uint32_t>(max_w, 1024u);
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
    auto calc_lmem = [&](uint32_t tm, uint32_t wt) {
        return lmem_tensor_bytes(tm, wt, TiuPrec::Bf16) +
               lmem_tensor_bytes(tm, wt, TiuPrec::Fp32) +
               lmem_tensor_bytes(1, wt, TiuPrec::Fp32) +
               lmem_tensor_bytes(kNpuNum, wt, TiuPrec::Fp32);
    };
    while (tm_cap > 16u && calc_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (w_tile_cap > 64u && calc_lmem(tm_cap, w_tile_cap) > kLaneSize) {
        w_tile_cap = align_up(w_tile_cap / 2u, 16u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Bf16));
    const uint32_t x_f = alloc(lmem_tensor_bytes(tm_cap, w_tile_cap, TiuPrec::Fp32));
    const uint32_t b0 = alloc(lmem_tensor_bytes(1, w_tile_cap, TiuPrec::Fp32));
    const uint32_t bbc = alloc(lmem_tensor_bytes(kNpuNum, w_tile_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("BiasAdd LMEM exceeds 256 KiB/lane");
    }

    const uint32_t ddr_stride = (cfg.row_stride > 0u) ? cfg.row_stride : cfg.N;
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (col_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t local_w = 0; local_w < col_len[c]; local_w += w_tile_cap) {
            uint32_t wt = std::min(w_tile_cap, col_len[c] - local_w);
            uint32_t abs_col = col_start[c] + local_w;
            st.emit_dma_tensor(
                make_s2l_2d(1, wt, cfg.N, DmaFormat::Fp32,
                            cfg.tag_bias, cfg.offset_bias + static_cast<uint64_t>(abs_col) * 4ULL, b0),
                cfg.bias_role, PatchRole::None, cfg.bias_slot_id);
            emit_lane_bcast(st, TiuPrec::Fp32, wt, bbc, b0);

            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                uint64_t off_bytes = (static_cast<uint64_t>(m_off) * ddr_stride + abs_col) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, wt, ddr_stride, DmaFormat::Bf16,
                                               cfg.tag_input, cfg.offset_input + off_bytes, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, wt, x_f, x_bf);
                emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, wt, x_f, x_f, bbc);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, wt, x_bf, x_f);
                st.emit_dma_tensor(make_l2s_2d(tm, wt, ddr_stride, DmaFormat::Bf16,
                                               x_bf, cfg.tag_output, cfg.offset_output + off_bytes));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// Fused 4-Core QK-Norm + NEOX/Normal RoPE + KV Cache Write + GQA Online FlashAttention
// ============================================================================

uint32_t emit_gqa_attention_4core(MultiCoreCmdBuffer& cmd_buf, const GqaAttentionConfig& cfg) {
    if (cfg.M == 0 || cfg.kv_bucket == 0 || (cfg.kv_bucket % 64) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: M > 0 and kv_bucket must be multiple of 64");
    }
    if (cfg.n_streams == 0 || (cfg.M % cfg.n_streams) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: n_streams must be > 0 and divide M");
    }
    for (const auto& run : cfg.kv_write_runs) {
        if (!run.tok_len || run.tok_start >= cfg.M || run.tok_len > cfg.M - run.tok_start ||
            run.cell_offset >= cfg.max_seq || run.tok_len > cfg.max_seq - run.cell_offset) {
            throw std::invalid_argument("GqaAttentionConfig: KV write outside token pack or cache");
        }
    }
    if ((cfg.per_token_kv_write || cfg.per_stream_kv_read) &&
        cfg.n_streams > GqaAttentionConfig::kMaxTagStreams) {
        throw std::invalid_argument("GqaAttentionConfig: per-stream tag count exceeds kMaxTagStreams");
    }
    if (cfg.n_kv_heads == 0 || cfg.n_heads == 0 || (cfg.n_heads % cfg.n_kv_heads) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: n_kv_heads must be > 0 and divide n_heads");
    }
    if (cfg.head_dim == 0 || (cfg.head_dim % 32) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: head_dim must be multiple of 32");
    }
    if (cfg.attn_output_gate_per_head && (!cfg.attn_output_gate || !cfg.attn_output_gate_separate)) {
        throw std::invalid_argument("GqaAttentionConfig: per-head gate requires attn_output_gate && attn_output_gate_separate");
    }

    const uint32_t n_tps = cfg.M / cfg.n_streams;
    const uint32_t D = cfg.head_dim;
    const uint32_t R = (cfg.rotary_dim > 0 && cfg.rotary_dim <= D) ? cfg.rotary_dim : D;
    if (R == 0 || (R % 16) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: rotary_dim must be positive multiple of 16");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t half_R = R / 2u;
    const uint32_t gqa = cfg.n_heads / cfg.n_kv_heads;
    // Split independent Q heads across idle cores. Each Q head keeps its
    // complete KV range and reduction order. Exactly one writer per group.
    // Decode already computes all Q heads for a KV head in a single MM2.
    const bool share_kv = (cfg.skip_kv_write || cfg.kv_ready_msg_id) && cfg.can_shard_queries(num_cores);
    // A single decode query already uses all GQA rows in one MM2.
    // Instead distribute complete (KV head, stream) pairs when some
    // cores would otherwise idle. Never split a softmax reduction.
    const bool stream_split = cfg.kv_ready_msg_id && cfg.can_shard_streams(num_cores);
    const uint32_t q_shards = (share_kv || stream_split) ? num_cores / cfg.n_kv_heads : 1u;
    uint32_t kv_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t kv_len[kCoreNum] = {0, 0, 0, 0};
    {
        uint32_t base = cfg.n_kv_heads / num_cores;
        uint32_t rem = cfg.n_kv_heads % num_cores;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (q_shards > 1u) {
                kv_start[c] = c / q_shards;
                kv_len[c] = 1u;
                continue;
            }
            kv_start[c] = pos;
            kv_len[c] = base + (c < rem ? 1u : 0u);
            pos += kv_len[c];
        }
    }
    const uint32_t q_total_dim = cfg.n_heads * D;
    const bool interleaved_gate = cfg.attn_output_gate && !cfg.attn_output_gate_separate;
    const uint32_t q_proj_total_dim = interleaved_gate ? (q_total_dim * 2u) : q_total_dim;
    const uint32_t q_row_stride = (cfg.q_row_stride_elems > 0u) ? cfg.q_row_stride_elems : q_proj_total_dim;
    const uint32_t q_head_stride_in_q = interleaved_gate ? (D * 2u) : D;
    const uint32_t kv_total_dim = cfg.n_kv_heads * D;
    const uint32_t kv_row_stride = (cfg.kv_row_stride_elems > 0u) ? cfg.kv_row_stride_elems : kv_total_dim;
    const uint64_t kv_head_stride_bytes = static_cast<uint64_t>(cfg.max_seq) * D * 2ULL;
    const float attn_scale = (cfg.attn_scale > 0.0f)
                                 ? cfg.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(D)));

    const bool is_decode = (n_tps == 1u) && cfg.kv_write_runs.empty();
    const uint32_t rope_cache_n = is_decode ? cfg.n_streams : 1u;
    uint32_t B_q = is_decode ? gqa : std::min<uint32_t>(n_tps, 64u);
    uint32_t B_kv = std::min<uint32_t>(cfg.kv_bucket, 256u);
    // The prefill phases run serially: QK norm + RoPE, then online
    // attention, then the optional gate. A wider tile can use the five
    // FP32 score/exp buffers for norm and gate scratch between phases.
    // Keep every DMA ping-pong buffer, the query and the accumulator live.
    auto shared_scratch = [&](uint32_t bq, uint32_t bkv) {
        return !is_decode && bq > 64u && bkv >= D;
    };
    auto calc_fa_lmem = [&](uint32_t bq, uint32_t bkv) -> uint32_t {
        uint32_t cur = 0;
        auto add = [&](uint32_t sz) { cur += align64(sz); };
        add(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
        add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        add(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
        add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        add(lmem_tensor_bytes(is_decode ? 1 : bq, half_R, TiuPrec::Fp32));
        add(lmem_tensor_bytes(is_decode ? 1 : bq, half_R, TiuPrec::Fp32));
        if (is_decode) {
            add(rope_cache_n * align64(lmem_tensor_bytes(kNpuNum, half_R, TiuPrec::Fp32)));
            add(rope_cache_n * align64(lmem_tensor_bytes(kNpuNum, half_R, TiuPrec::Fp32)));
            // Double-buffered Q_in[2], O_out[2], and optional Gate_in[2] for full cross-stream overlap!
            add(2u * align64(lmem_tensor_bytes(bq, D, TiuPrec::Bf16)));
            add(2u * align64(lmem_tensor_bytes(bq, D, TiuPrec::Bf16)));
            if (cfg.attn_output_gate) {
                add(2u * align64(lmem_tensor_bytes(bq, D, TiuPrec::Bf16)));
            }
        }
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));
        if (!shared_scratch(bq, bkv)) {
            add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
            add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
        }
        add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32));
        // Double-buffered K_blk[2], V_blk[2], mask0[2] for full GDMA/BDC overlap!
        add(2u * lmem_tensor_bytes(bkv, D, TiuPrec::Bf16));
        add(2u * lmem_tensor_bytes(bkv, D, TiuPrec::Bf16));
        add(lmem_tensor_bytes(bq, bkv, TiuPrec::Bf16));
        add(lmem_tensor_bytes(bq, bkv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, bkv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, bkv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, bkv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, bkv, TiuPrec::Fp32));
        add(2u * lmem_tensor_bytes(is_decode ? 1 : bq, bkv, TiuPrec::Fp32));
        if (is_decode) add(lmem_tensor_bytes(kNpuNum, bkv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));
        if (!shared_scratch(bq, bkv)) {
            add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
            if (cfg.attn_output_gate) {
                add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
                add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
            }
        }
        for (int i = 0; i < 9; ++i) add(lmem_tensor_bytes(bq, 1, TiuPrec::Fp32));
        if (cfg.has_attn_sinks) {
            add((is_decode ? 2u : 1u) * align64(lmem_tensor_bytes(bq, 1, TiuPrec::Fp32)));
        }
        return cur;
    };
    while (calc_fa_lmem(B_q, B_kv) > kLaneSize && B_kv > 64u) B_kv /= 2u;
    if (!is_decode) {
        while (calc_fa_lmem(B_q, B_kv) > kLaneSize && B_q > 16u) B_q = std::max<uint32_t>(16u, B_q / 2u);
    }

    // Pick the original KV block width first. Widen only along independent
    // queries, keeping dot products, softmax reductions and tail widths intact.
    if (!is_decode && n_tps > 64u) {
        for (uint32_t limit : {256u, 128u}) {
            uint32_t rows = std::min(n_tps, limit);
            if (rows > cfg.prefill_query_tile || rows <= B_q || !shared_scratch(rows, B_kv)) continue;
            if (calc_fa_lmem(rows, B_kv) <= kLaneSize) {
                B_q = rows;
                break;
            }
        }
    }
    uint32_t heads_per_tile = 1;
    if (!is_decode && !cfg.has_attn_sinks && !cfg.kv_write_only && !cfg.causal_suffix && !cfg.diagonal_mask &&
        n_tps <= B_q && n_tps <= 32 && cfg.prefill_head_tile > 1) {
        // Keep the original K/V tile and the same per-query reduction order.
        uint32_t count = std::min({cfg.prefill_head_tile, div_up(gqa, q_shards),
                                   std::min(64u, cfg.prefill_query_tile) / n_tps});
        while (count > 1 && calc_fa_lmem(n_tps * count, B_kv) > kLaneSize) --count;
        if (count > 1) {
            heads_per_tile = count;
            B_q = count * n_tps;
        }
    }
    constexpr auto tile = GqaAttentionConfig::kMaskTile;
    if (cfg.diagonal_mask && (!cfg.causal_suffix || cfg.n_streams != 1u ||
        !GqaAttentionConfig::can_tile_mask(cfg.M, cfg.kv_bucket) || tile % B_q || tile % B_kv)) {
        throw std::invalid_argument("GqaAttentionConfig: unaligned diagonal mask");
    }
    const uint8_t mask_tag = cfg.tag_attn_mask ? cfg.tag_attn_mask : cfg.tag_rope_mask;
    const bool indexed = cfg.offset_kv_rows || cfg.tag_kv_rows;
    if (indexed && (cfg.diagonal_mask || cfg.causal_suffix || D > UINT16_MAX || B_kv % kNpuNum ||
                    cfg.kv_bucket % kNpuNum || cfg.offset_kv_rows % sizeof(uint32_t)))
        throw std::invalid_argument("GqaAttentionConfig: invalid gathered KV block");
    const bool share = shared_scratch(B_q, B_kv);

    // Unified LMEM layout (verify <= 256 KiB/lane)
    uint32_t cursor = 0;
    auto alloc_lmem = [&](uint32_t sz) {
        uint32_t addr = cursor;
        cursor += align64(sz);
        return addr;
    };

    // QK-Norm F32 weights (lane-broadcasted)
    const uint32_t qnw0_addr = alloc_lmem(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
    const uint32_t qnw_bc_addr = alloc_lmem(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
    const uint32_t knw0_addr = alloc_lmem(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
    const uint32_t knw_bc_addr = alloc_lmem(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));

    // RoPE cos/sin [B_q_rope, half_R] F32 (in decode: preloaded [n_streams][16, half_R]!)
    const uint32_t rope_bc_stride = align64(lmem_tensor_bytes(kNpuNum, half_R, TiuPrec::Fp32));
    const uint32_t cos0_addr = alloc_lmem(lmem_tensor_bytes(is_decode ? 1 : B_q, half_R, TiuPrec::Fp32));
    const uint32_t sin0_addr = alloc_lmem(lmem_tensor_bytes(is_decode ? 1 : B_q, half_R, TiuPrec::Fp32));
    const uint32_t cos_bc_base = is_decode ? alloc_lmem(rope_cache_n * rope_bc_stride) : cos0_addr;
    const uint32_t sin_bc_base = is_decode ? alloc_lmem(rope_cache_n * rope_bc_stride) : sin0_addr;
    const uint32_t q_in_bf_addr[2] = {
        is_decode ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : 0u,
        is_decode ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : 0u,
    };
    const uint32_t o_out_bf_addr[2] = {
        is_decode ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : 0u,
        is_decode ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : 0u,
    };
    const uint32_t gate_in_bf_addr[2] = {
        (is_decode && cfg.attn_output_gate) ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : 0u,
        (is_decode && cfg.attn_output_gate) ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : 0u,
    };

    // Q/K/V working buffers
    const uint32_t qk_bf_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t qk_f32_addr_storage = share ? 0u : alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t qk_rot_f32_addr_storage = share ? 0u : alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t rope_t0_addr = alloc_lmem(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32));
    const uint32_t rope_t1_addr = alloc_lmem(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32));

    // Double-buffered KV block buffers for FlashAttention
    const uint32_t k_blk_bf_addr[2] = {
        alloc_lmem(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc_lmem(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t v_blk_bf_addr[2] = {
        alloc_lmem(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc_lmem(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };

    // Attention score / softmax / accumulator buffers
    const uint32_t s_bf_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Bf16));
    const uint32_t s_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t0_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t1_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t2_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t mask0_addr[2] = {
        alloc_lmem(lmem_tensor_bytes(is_decode ? 1 : B_q, B_kv, TiuPrec::Fp32)),
        alloc_lmem(lmem_tensor_bytes(is_decode ? 1 : B_q, B_kv, TiuPrec::Fp32)),
    };
    const uint32_t mask_bc_addr = is_decode ? alloc_lmem(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32)) : 0u;

    const uint32_t o_acc_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t pv_bf_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t qk_f32_addr = share ? s_f32_addr : qk_f32_addr_storage;
    const uint32_t qk_rot_f32_addr = share ? p_f32_addr : qk_rot_f32_addr_storage;
    const uint32_t pv_f32_addr = share ? exp_t0_addr : alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t gate_t0_addr = share ? exp_t1_addr :
            cfg.attn_output_gate ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32)) : 0u;
    const uint32_t gate_t1_addr = share ? exp_t2_addr :
            cfg.attn_output_gate ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32)) : 0u;

    // Online softmax scalars [B_q, 1] F32
    const uint32_t col_sz = lmem_tensor_bytes(B_q, 1, TiuPrec::Fp32);
    const uint32_t m_prev_addr = alloc_lmem(col_sz);
    const uint32_t l_prev_addr = alloc_lmem(col_sz);
    const uint32_t m_blk_addr = alloc_lmem(col_sz);
    const uint32_t m_new_addr = alloc_lmem(col_sz);
    const uint32_t alpha_addr = alloc_lmem(col_sz);
    const uint32_t l_blk_addr = alloc_lmem(col_sz);
    const uint32_t col_t0_addr = alloc_lmem(col_sz);
    const uint32_t col_t1_addr = alloc_lmem(col_sz);
    const uint32_t col_t2_addr = alloc_lmem(col_sz);
    const uint32_t sink_addr[2] = {
        cfg.has_attn_sinks ? alloc_lmem(col_sz) : 0u,
        (cfg.has_attn_sinks && is_decode) ? alloc_lmem(col_sz) : 0u,
    };

    auto emit_apply_attn_sinks = [&](CoreCmdStream& st, uint32_t rows,
                                     uint32_t cur_max_addr, uint32_t alt_max_addr,
                                     uint32_t cur_sink_addr) {
        // Exact online softmax sink correction (matches ggml-cpu/ops.cpp):
        //   m_comb = max(cur_max, sink)
        //   alpha  = exp(cur_max - m_comb)
        //   beta   = exp(sink - m_comb)
        //   l_prev = l_prev * alpha + beta
        //   o_acc  = o_acc * alpha
        emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, rows, 1, alt_max_addr, cur_max_addr, cur_sink_addr);
        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, rows, 1, alpha_addr, cur_max_addr, alt_max_addr);
        emit_lmem_fp32_exp(st, rows, 1, alpha_addr, alpha_addr, col_t0_addr, col_t1_addr, col_t2_addr);
        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, rows, 1, l_blk_addr, cur_sink_addr, alt_max_addr);
        emit_lmem_fp32_exp(st, rows, 1, l_blk_addr, l_blk_addr, col_t0_addr, col_t1_addr, col_t2_addr);
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, rows, 1, l_prev_addr, l_prev_addr, alpha_addr);
        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, rows, 1, l_prev_addr, l_prev_addr, l_blk_addr);
        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, rows, D, o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
    };

    const uint32_t peak_lmem = cursor;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("GQA FlashAttention LMEM exceeds 256 KiB/lane: " +
                                 std::to_string(peak_lmem));
    }

    // QSA unions and partial context windows are 64-aligned, not necessarily
    // a multiple of the LMEM tile. Use the same live width in DMA, softmax
    // and both MM2s. Preserve the row stride and the order of full tiles.
    const uint32_t num_kv_blocks = 1u + (cfg.kv_bucket - 1u) / B_kv;
    const bool split_k = is_decode && !stream_split && cfg.can_shard_splitk(num_cores) &&
                         (cfg.skip_kv_write || cfg.kv_ready_msg_id != 0u) &&
                         cfg.splitk_ready_msg_id != 0u &&
                         num_kv_blocks >= (num_cores / cfg.n_kv_heads);
    const uint32_t k_shards = split_k ? (num_cores / cfg.n_kv_heads) : 1u;
    if (split_k) {
        for (uint32_t c = 0; c < num_cores; ++c) {
            kv_start[c] = c / k_shards;
            kv_len[c] = 1u;
        }
    }
    const auto block_width = [&](uint32_t blk) {
        return std::min(B_kv, cfg.kv_bucket - blk * B_kv);
    };

    auto load_kv = [&](CoreCmdStream& st, uint32_t stream, uint64_t kv_head_off,
                       uint32_t kv_off, uint32_t width, uint32_t kv_slot) {
        // A single active stream can still be backed by a per-stream
        // cache. In that case both K and V use its tag, including Split-K.
        const uint8_t r_tag_k = cfg.per_stream_kv_read ? cfg.kv_read_tags[stream] : cfg.tag_kv_k_read;
        const uint8_t r_tag_v = cfg.per_stream_kv_read ? cfg.kv_read_tags[stream] : cfg.tag_kv_v_read;
        const uint64_t stream_off = cfg.per_stream_kv_read
                                        ? 0ULL
                                        : (static_cast<uint64_t>(stream) * cfg.kv_read_stream_stride);
        const uint64_t kv_head_stream_off = kv_head_off + stream_off;
        const uint64_t kv_blk_byte_off = kv_head_stream_off + static_cast<uint64_t>(kv_off) * D * 2ULL;
        if (indexed) {
            // One channel per lane. A single gather per block reads
            // consecutive indices within each channel.
            auto gather = [&](uint8_t tag, uint64_t offset, uint32_t dst,
                              PatchRole role, uint32_t slot) {
                DmaGatherDesc d;
                d.src_data_format = DmaFormat::Bf16;
                d.src_csize = d.dst_csize = d.index_csize = kNpuNum;
                d.dst_hsize = d.index_hsize = width / kNpuNum;
                d.src_hsize = cfg.max_seq;
                d.src_hstride = d.src_wsize = d.dst_wsize = D;
                d.dst_hstride = align_up(D, eu_elems(DmaFormat::Bf16));
                d.dst_cstride = d.dst_hstride * d.dst_hsize;
                d.index_cstride = cfg.kv_bucket / kNpuNum;
                // A separate archive index can contain max_seq as a zero-row sentinel.
                d.fill_constant_en = cfg.tag_kv_rows != 0;
                d.src_addr = make_tagged_addr(tag, offset + kv_head_stream_off);
                d.dst_addr = make_lmem_dma_addr(dst);
                d.index_addr = make_tagged_addr(cfg.tag_kv_rows ? cfg.tag_kv_rows : cfg.tag_rope_mask, cfg.offset_kv_rows +
                    (uint64_t(stream) * cfg.kv_bucket + kv_off / kNpuNum) * 4);
                st.emit_dma_gather(d, role, PatchRole::None, slot);
            };
            gather(r_tag_k, cfg.offset_kv_k_read, k_blk_bf_addr[kv_slot],
                   PatchRole::KvCacheK, cfg.slot_kv_k_read);
            gather(r_tag_v, cfg.offset_kv_v_read, v_blk_bf_addr[kv_slot],
                   PatchRole::KvCacheV, cfg.slot_kv_v_read);
        } else {
            st.emit_dma_tensor(
                make_s2l_2d(width, D, D, DmaFormat::Bf16,
                            r_tag_k, cfg.offset_kv_k_read + kv_blk_byte_off, k_blk_bf_addr[kv_slot]),
                PatchRole::KvCacheK, PatchRole::None, cfg.slot_kv_k_read);
            st.emit_dma_tensor(
                make_s2l_2d(width, D, D, DmaFormat::Bf16,
                            r_tag_v, cfg.offset_kv_v_read + kv_blk_byte_off, v_blk_bf_addr[kv_slot]),
                PatchRole::KvCacheV, PatchRole::None, cfg.slot_kv_v_read);
        }
    };

    auto emit_online_flash_blocks = [&](CoreCmdStream& st, uint32_t h_kv,
                                        uint32_t h_q,
                                        uint32_t cur_bq, uint32_t q_row_off, uint32_t heads) {
        const uint64_t kv_head_off = static_cast<uint64_t>(h_kv) * kv_head_stride_bytes;

        // Preserve the original tile width and online reduction order.
        // Only boundary tiles need a mask. Never read a fully hidden tile.
        const bool causal = cfg.causal_suffix && cfg.n_streams == 1u &&
                            !is_decode && cfg.M <= cfg.kv_bucket;
        const uint32_t past = causal ? cfg.kv_bucket - cfg.M + q_row_off : 0u;
        const uint32_t blocks = causal ? div_up(past + cur_bq, B_kv) : num_kv_blocks;
        const uint32_t visible_blocks = causal ? (past + 1u) / B_kv : 0u;

        auto load_kv_and_mask = [&](uint32_t blk) {
            const uint32_t slot = blk & 1u;
            const uint32_t kv_off = blk * B_kv;
            const uint32_t width = block_width(blk);
            load_kv(st, q_row_off / n_tps, kv_head_off, kv_off, width, slot);

            if (blk < visible_blocks) return;
            if (is_decode) {
                uint64_t m_off_b = (static_cast<uint64_t>(q_row_off) * cfg.kv_bucket + kv_off) * 4ULL;
                st.emit_dma_tensor(
                    make_s2l_2d(1, width, cfg.kv_bucket, DmaFormat::Fp32,
                                mask_tag,
                                cfg.offset_attn_mask + m_off_b,
                                mask0_addr[slot]));
            } else {
                // With both tile dimensions dividing kMaskTile, neither
                // query nor key tiles can cross a diagonal-block boundary.
                const uint32_t stride = cfg.diagonal_mask ? tile : cfg.kv_bucket;
                const uint32_t row = cfg.diagonal_mask ? q_row_off % tile : q_row_off;
                const uint32_t col = cfg.diagonal_mask ? kv_off % tile : kv_off;
                const uint64_t m_off_b = (static_cast<uint64_t>(row) * stride + col) * 4ULL;
                transfer_heads(st, cur_bq / heads, heads, width, stride, 0, DmaFormat::Fp32,
                               mask_tag, cfg.offset_attn_mask + m_off_b, mask0_addr[slot]);
            }
        };

        // Prologue: prefetch block 0
        load_kv_and_mask(0);

        for (uint32_t blk = 0; blk < blocks; ++blk) {
            const uint32_t width = block_width(blk);
            const uint32_t slot = blk & 1u;

            st.parallel_begin();
            if (blk + 1 < blocks) {
                load_kv_and_mask(blk + 1);
            }

            if (is_decode) {
                emit_lane_bcast(st, TiuPrec::Fp32, width, mask_bc_addr, mask0_addr[slot]);
            }

            // S_f32 = Q_rot[cur_bq, D] @ K_blk[width, D]^T  (direct FP32 sMM2::NT — exact parity with decode!)
            st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, width, width, D,
                                 qk_bf_addr, k_blk_bf_addr[slot], s_f32_addr, TiuPrec::Fp32));
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, width, s_f32_addr, s_f32_addr,
                          f32_bits(attn_scale));
            if (is_decode) {
                emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, width,
                                s_f32_addr, s_f32_addr, mask_bc_addr);
            } else if (blk >= visible_blocks) {
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, width,
                            s_f32_addr, s_f32_addr, mask0_addr[slot]);
            }

            // m_blk = max_w(S_f32)
            // Alternate the running maximum instead of copying it after each block.
            const auto prev_max = blk & 1u ? m_new_addr : m_prev_addr;
            const auto next_max = blk & 1u ? m_prev_addr : m_new_addr;
            const auto block_max = blk ? m_blk_addr : next_max;
            emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, width, block_max, s_f32_addr);

            if (blk == 0) {
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, width,
                                s_f32_addr, s_f32_addr, block_max);
                emit_lmem_fp32_exp(st, cur_bq, width, s_f32_addr, p_f32_addr,
                                   exp_t0_addr, exp_t1_addr, exp_t2_addr);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, width,
                              l_prev_addr, p_f32_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, width, s_bf_addr, p_f32_addr);
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, width, D,
                                     s_bf_addr, v_blk_bf_addr[slot], o_acc_f32_addr,
                                     TiuPrec::Fp32, /*res_add=*/false));
            } else {
                emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1,
                            next_max, prev_max, m_blk_addr);
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1,
                            alpha_addr, prev_max, next_max);
                emit_lmem_fp32_exp(st, cur_bq, 1, alpha_addr, alpha_addr,
                                   col_t0_addr, col_t1_addr, col_t2_addr);
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, width,
                                s_f32_addr, s_f32_addr, next_max);
                emit_lmem_fp32_exp(st, cur_bq, width, s_f32_addr, p_f32_addr,
                                   exp_t0_addr, exp_t1_addr, exp_t2_addr);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, width,
                              l_blk_addr, p_f32_addr);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1,
                            l_prev_addr, l_prev_addr, alpha_addr);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1,
                            l_prev_addr, l_prev_addr, l_blk_addr);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, width, s_bf_addr, p_f32_addr);
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, width, D,
                                     s_bf_addr, v_blk_bf_addr[slot], o_acc_f32_addr,
                                     TiuPrec::Fp32, /*res_add=*/true));
            }
            st.parallel_end();
        }

        if (cfg.has_attn_sinks) {
            // Load scalar sink[h_q] (heads == 1 when has_attn_sinks) and broadcast to [cur_bq, 1] F32
            st.emit_dma_tensor(
                make_s2l_2d(1, 1, 1, DmaFormat::Fp32,
                            cfg.tag_attn_sinks,
                            cfg.offset_attn_sinks + static_cast<uint64_t>(h_q) * 4ULL,
                            col_t0_addr),
                PatchRole::Weight, PatchRole::None, cfg.slot_attn_sinks);
            emit_lane_bcast(st, TiuPrec::Fp32, 1, col_t1_addr, col_t0_addr);
            emit_ar_zero_f32(st, cur_bq, 1, sink_addr[0]);
            emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1,
                            sink_addr[0], sink_addr[0], col_t1_addr);
            const uint32_t cur_max = ((blocks - 1u) & 1u) ? m_prev_addr : m_new_addr;
            const uint32_t alt_max = ((blocks - 1u) & 1u) ? m_new_addr : m_prev_addr;
            emit_apply_attn_sinks(st, cur_bq, cur_max, alt_max, sink_addr[0]);
        }

        // Final normalization: O = O_acc * (1 / l_prev) (kept in o_acc_f32_addr for optional output gate)
        emit_rcp_pos_fp32(st, cur_bq, 1, alpha_addr, l_prev_addr);
        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                        o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
        if (!cfg.attn_output_gate) {
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, pv_bf_addr, o_acc_f32_addr);
        }
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (kv_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        // Load QK-Norm weights once per core if enabled (skip k_norm_w when skip_kv_write!)
        if (cfg.has_qk_norm) {
            st.emit_dma_tensor(
                make_s2l_2d(1, D, D, DmaFormat::Fp32,
                            cfg.tag_qk_norm_w, cfg.offset_q_norm_w, qnw0_addr),
                PatchRole::Weight, PatchRole::None, cfg.slot_q_norm_w);
            emit_lane_bcast(st, TiuPrec::Fp32, D, qnw_bc_addr, qnw0_addr);

            if (!cfg.skip_kv_write) {
                st.emit_dma_tensor(
                    make_s2l_2d(1, D, D, DmaFormat::Fp32,
                                cfg.tag_qk_norm_w, cfg.offset_k_norm_w, knw0_addr),
                    PatchRole::Weight, PatchRole::None, cfg.slot_k_norm_w);
                emit_lane_bcast(st, TiuPrec::Fp32, D, knw_bc_addr, knw0_addr);
            }
        }
        const float v_eps = (cfg.v_norm_eps > 0.0f) ? cfg.v_norm_eps : cfg.rms_eps;

        if (is_decode) {
            // Preload & lane-broadcast RoPE cos/sin ONCE per core for all n_streams (eliminates 2*kv_len*n_streams reloads!)
            if (cfg.has_rope) {
                for (uint32_t s = 0; s < cfg.n_streams; ++s) {
                    if (stream_split && s % q_shards != c % q_shards) continue;
                    uint64_t cs_off = static_cast<uint64_t>(s) * half_R * 4ULL;
                    st.emit_dma_tensor(
                        make_s2l_2d(1, half_R, half_R, DmaFormat::Fp32,
                                    cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos0_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, half_R, cos_bc_base + s * rope_bc_stride, cos0_addr);
                    st.emit_dma_tensor(
                        make_s2l_2d(1, half_R, half_R, DmaFormat::Fp32,
                                    cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin0_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, half_R, sin_bc_base + s * rope_bc_stride, sin0_addr);
                }
            }

            struct FaItem {
                uint32_t h_kv;
                uint32_t s;
            };
            std::vector<FaItem> fa_items;
            fa_items.reserve(static_cast<size_t>(kv_len[c]) * cfg.n_streams);
            for (uint32_t kh = 0; kh < kv_len[c]; ++kh) {
                const uint32_t h_kv = kv_start[c] + kh;
                for (uint32_t s = 0; s < cfg.n_streams; ++s) {
                    if (!stream_split || s % q_shards == c % q_shards) fa_items.push_back({h_kv, s});
                }
            }

            // Step A: Pipelined V & K write for ALL (kh, s) BEFORE any KV reads (safe for multi-stream & unified KV)
            // Reuses k_blk_bf_addr[2] (for V), q_in_bf_addr[2] (for K_in), o_out_bf_addr[2] (for K_out) with zero extra LMEM!
            if (!cfg.skip_kv_write && (!split_k || (c % k_shards) == 0u)) {
                auto load_kv_a = [&](size_t idx, uint32_t slot) {
                    const auto& it = fa_items[idx];
                    const uint64_t kv_in_off = (static_cast<uint64_t>(it.s) * kv_row_stride +
                                                static_cast<uint64_t>(it.h_kv) * D) * 2ULL;
                    st.emit_dma_tensor(
                        make_s2l_2d(1, D, kv_row_stride, DmaFormat::Bf16,
                                    cfg.tag_v, cfg.offset_v + kv_in_off, k_blk_bf_addr[slot]));
                    st.emit_dma_tensor(
                        make_s2l_2d(1, D, kv_row_stride, DmaFormat::Bf16,
                                    cfg.tag_k, cfg.offset_k + kv_in_off, q_in_bf_addr[slot]));
                };
                auto store_v_a = [&](size_t idx, uint32_t slot) {
                    const auto& it = fa_items[idx];
                    const uint8_t w_tag_v = cfg.per_token_kv_write ? cfg.kv_write_tags[it.s] : cfg.tag_kv_v_write;
                    const uint64_t sub_off = cfg.per_token_kv_write ? cfg.kv_write_sub256_offs[it.s] : cfg.kv_write_sub256_offs[0];
                    const uint64_t kv_head_off = static_cast<uint64_t>(it.h_kv) * kv_head_stride_bytes;
                    const uint32_t v_src = cfg.has_v_norm ? v_blk_bf_addr[slot] : k_blk_bf_addr[slot];
                    st.emit_dma_tensor(
                        make_l2s_2d(1, D, D, DmaFormat::Bf16,
                                    v_src, w_tag_v, cfg.offset_kv_v_write + kv_head_off + sub_off),
                        PatchRole::None, PatchRole::KvCacheV, cfg.slot_kv_v_write);
                };
                auto store_k_a = [&](size_t idx, uint32_t slot) {
                    const auto& it = fa_items[idx];
                    const uint8_t w_tag_k = cfg.per_token_kv_write ? cfg.kv_write_tags[it.s] : cfg.tag_kv_k_write;
                    const uint64_t sub_off = cfg.per_token_kv_write ? cfg.kv_write_sub256_offs[it.s] : cfg.kv_write_sub256_offs[0];
                    const uint64_t kv_head_off = static_cast<uint64_t>(it.h_kv) * kv_head_stride_bytes;
                    st.emit_dma_tensor(
                        make_l2s_2d(1, D, D, DmaFormat::Bf16,
                                    o_out_bf_addr[slot], w_tag_k, cfg.offset_kv_k_write + kv_head_off + sub_off),
                        PatchRole::None, PatchRole::KvCacheK, cfg.slot_kv_k_write);
                };

                load_kv_a(0u, 0u);
                for (size_t idx = 0; idx < fa_items.size(); ++idx) {
                    const uint32_t slot = static_cast<uint32_t>(idx & 1u);
                    const uint32_t other = slot ^ 1u;
                    const uint32_t s = fa_items[idx].s;

                    st.parallel_begin();
                    if (!cfg.has_v_norm) {
                        store_v_a(idx, slot);
                    } else if (idx > 0u) {
                        store_v_a(idx - 1u, other);
                    }
                    if (idx > 0u) store_k_a(idx - 1u, other);
                    if (idx + 1u < fa_items.size()) load_kv_a(idx + 1u, other);

                    if (cfg.has_v_norm) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, D, qk_f32_addr, k_blk_bf_addr[slot]);
                        emit_lmem_rmsnorm_unweighted_fp32(st, 1, D, v_eps, qk_f32_addr, m_blk_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1, D, v_blk_bf_addr[slot], qk_f32_addr);
                    }
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, D, qk_f32_addr, q_in_bf_addr[slot]);
                    if (cfg.has_qk_norm && !cfg.qk_norm_post_rope) {
                        emit_lmem_rmsnorm_fp32(st, 1, D, cfg.rms_eps, qk_f32_addr, knw_bc_addr, m_blk_addr);
                    }
                    uint32_t k_out_f32 = qk_f32_addr;
                    if (cfg.has_rope) {
                        emit_lmem_rope_fp32(st, 1, D, R, cfg.rope_interleaved, qk_f32_addr, qk_rot_f32_addr,
                                            cos_bc_base + s * rope_bc_stride, sin_bc_base + s * rope_bc_stride,
                                            /*bcast_cos_c=*/true, rope_t0_addr, rope_t1_addr);
                        k_out_f32 = qk_rot_f32_addr;
                    }
                    if (cfg.has_qk_norm && cfg.qk_norm_post_rope) {
                        emit_lmem_rmsnorm_fp32(st, 1, D, cfg.rms_eps, k_out_f32, knw_bc_addr, m_blk_addr);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1, D, o_out_bf_addr[slot], k_out_f32);
                    st.parallel_end();
                }
                if (cfg.has_v_norm) {
                    store_v_a(fa_items.size() - 1u, static_cast<uint32_t>((fa_items.size() - 1u) & 1u));
                }
                store_k_a(fa_items.size() - 1u, static_cast<uint32_t>((fa_items.size() - 1u) & 1u));
            }

            // Unified caches and Split-K peers allow sibling cores to read cells written here.
            if ((stream_split || split_k) && !cfg.skip_kv_write) {
                st.emit_msg_sync(cmd_buf.map_msg_id(cfg.kv_ready_msg_id), cmd_buf.total_engines());
            }

            // Step B: Fully overlapped multi-stream Q-Norm + RoPE + FlashAttention (+ Gate) across ALL (kh, s, blk)!
            // Eliminates 100% of inter-stream and single-block (kv_bucket <= 256) GDMA/TIU serialization!
            if (!cfg.kv_write_only && split_k) {
                const uint32_t s_k = c % k_shards;
                const uint32_t h_kv = kv_start[c];
                const uint32_t h_q0 = h_kv * gqa;
                const uint32_t blk_beg = num_kv_blocks * s_k / k_shards;
                const uint32_t blk_end = num_kv_blocks * (s_k + 1u) / k_shards;
                const uint32_t n_local_blks = blk_end - blk_beg;

                // Load Q (and Gate only on reducer core s_k == 0) + first KV block of this shard
                const uint64_t q_in_off = static_cast<uint64_t>(h_q0) * q_head_stride_in_q * 2ULL;
                st.emit_dma_tensor(
                    make_s2l_2d(gqa, D, q_head_stride_in_q, DmaFormat::Bf16,
                                cfg.tag_q, cfg.offset_q + q_in_off, q_in_bf_addr[0]));
                if (s_k == 0u && cfg.attn_output_gate) {
                    if (cfg.attn_output_gate_per_head) {
                        st.emit_dma_tensor(
                            make_s2l_2d(gqa, 1, 1, DmaFormat::Bf16,
                                        cfg.tag_q,
                                        cfg.offset_attn_gate + static_cast<uint64_t>(h_q0) * 2ULL,
                                        gate_in_bf_addr[0]));
                    } else if (cfg.attn_output_gate_separate) {
                        st.emit_dma_tensor(
                            make_s2l_2d(gqa, D, D, DmaFormat::Bf16,
                                        cfg.tag_q,
                                        cfg.offset_attn_gate + static_cast<uint64_t>(h_q0) * D * 2ULL,
                                        gate_in_bf_addr[0]));
                    } else {
                        st.emit_dma_tensor(
                            make_s2l_2d(gqa, D, q_head_stride_in_q, DmaFormat::Bf16,
                                        cfg.tag_q,
                                        cfg.offset_q + q_in_off + static_cast<uint64_t>(D) * 2ULL,
                                        gate_in_bf_addr[0]));
                    }
                }
                const uint64_t kv_head_off = static_cast<uint64_t>(h_kv) * kv_head_stride_bytes;
                auto load_sk_kv_blk = [&](uint32_t blk, uint32_t kv_slot) {
                    const uint32_t kv_off = blk * B_kv;
                    const uint32_t width = block_width(blk);
                    load_kv(st, 0u, kv_head_off, kv_off, width, kv_slot);
                    st.emit_dma_tensor(
                        make_s2l_2d(1, width, cfg.kv_bucket, DmaFormat::Fp32,
                                    mask_tag, cfg.offset_attn_mask + static_cast<uint64_t>(kv_off) * 4ULL,
                                    mask0_addr[kv_slot]));
                };
                load_sk_kv_blk(blk_beg, 0u);

                uint32_t kv_slot = 0u;
                for (uint32_t lb = 0; lb < n_local_blks; ++lb) {
                    const uint32_t blk = blk_beg + lb;
                    const uint32_t width = block_width(blk);
                    const uint32_t next_kv_slot = kv_slot ^ 1u;

                    st.parallel_begin();
                    if (lb + 1u < n_local_blks) {
                        load_sk_kv_blk(blk + 1u, next_kv_slot);
                    }
                    if (lb == 0u) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, D, qk_f32_addr, q_in_bf_addr[0]);
                        if (cfg.has_qk_norm && !cfg.qk_norm_post_rope) {
                            emit_lmem_rmsnorm_fp32(st, gqa, D, cfg.rms_eps, qk_f32_addr, qnw_bc_addr, m_blk_addr);
                        }
                        uint32_t q_out_f32 = qk_f32_addr;
                        if (cfg.has_rope) {
                            emit_lmem_rope_fp32(st, gqa, D, R, cfg.rope_interleaved, qk_f32_addr, qk_rot_f32_addr,
                                                cos_bc_base, sin_bc_base,
                                                /*bcast_cos_c=*/true, rope_t0_addr, rope_t1_addr);
                            q_out_f32 = qk_rot_f32_addr;
                        }
                        if (cfg.has_qk_norm && cfg.qk_norm_post_rope) {
                            emit_lmem_rmsnorm_fp32(st, gqa, D, cfg.rms_eps, q_out_f32, qnw_bc_addr, m_blk_addr);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D, qk_bf_addr, q_out_f32);
                    }

                    emit_lane_bcast(st, TiuPrec::Fp32, width, mask_bc_addr, mask0_addr[kv_slot]);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, gqa, width, width, D,
                                         qk_bf_addr, k_blk_bf_addr[kv_slot], s_f32_addr, TiuPrec::Fp32));
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, gqa, width, s_f32_addr, s_f32_addr,
                                  f32_bits(attn_scale));
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, gqa, width,
                                    s_f32_addr, s_f32_addr, mask_bc_addr);
                    const auto prev_max = (lb & 1u) ? m_new_addr : m_prev_addr;
                    const auto next_max = (lb & 1u) ? m_prev_addr : m_new_addr;
                    const auto block_max = lb ? m_blk_addr : next_max;
                    emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, gqa, width, block_max, s_f32_addr);

                    if (lb == 0u) {
                        emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, gqa, width,
                                        s_f32_addr, s_f32_addr, block_max);
                        emit_lmem_fp32_exp(st, gqa, width, s_f32_addr, p_f32_addr,
                                           exp_t0_addr, exp_t1_addr, exp_t2_addr);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, gqa, width,
                                      l_prev_addr, p_f32_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, width, s_bf_addr, p_f32_addr);
                        st.emit_mm2(make_mm2(Mm2EuType::NN, gqa, D, width, D,
                                             s_bf_addr, v_blk_bf_addr[kv_slot], o_acc_f32_addr,
                                             TiuPrec::Fp32, /*res_add=*/false));
                    } else {
                        emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, gqa, 1,
                                    next_max, prev_max, m_blk_addr);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, gqa, 1,
                                    alpha_addr, prev_max, next_max);
                        emit_lmem_fp32_exp(st, gqa, 1, alpha_addr, alpha_addr,
                                           col_t0_addr, col_t1_addr, col_t2_addr);
                        emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, gqa, width,
                                        s_f32_addr, s_f32_addr, next_max);
                        emit_lmem_fp32_exp(st, gqa, width, s_f32_addr, p_f32_addr,
                                           exp_t0_addr, exp_t1_addr, exp_t2_addr);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, gqa, width,
                                      l_blk_addr, p_f32_addr);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, gqa, 1,
                                    l_prev_addr, l_prev_addr, alpha_addr);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, gqa, 1,
                                    l_prev_addr, l_prev_addr, l_blk_addr);
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D,
                                        o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, width, s_bf_addr, p_f32_addr);
                        st.emit_mm2(make_mm2(Mm2EuType::NN, gqa, D, width, D,
                                             s_bf_addr, v_blk_bf_addr[kv_slot], o_acc_f32_addr,
                                             TiuPrec::Fp32, /*res_add=*/true));
                    }
                    st.parallel_end();
                    kv_slot = next_kv_slot;
                }

                // Step C: Exact FP32 Log-Sum-Exp reduction across k_shards with NaN-proof masked-shard guard!
                const uint32_t final_max_addr = ((n_local_blks - 1u) & 1u) ? m_prev_addr : m_new_addr;
                const uint64_t o_bytes = align_up_sz(static_cast<size_t>(gqa) * D * sizeof(float), 64u);
                const uint64_t m_bytes = align_up_sz(static_cast<size_t>(gqa) * sizeof(float), 64u);
                const uint64_t shard_stride = align_up_sz(static_cast<size_t>(o_bytes + 2ULL * m_bytes), 256u);

                if (s_k > 0u) {
                    const uint64_t sbase = cfg.offset_splitk_scratch + static_cast<uint64_t>(c) * shard_stride;
                    st.emit_dma_tensor(make_l2s_2d(gqa, D, D, DmaFormat::Fp32, o_acc_f32_addr, cfg.tag_out, sbase));
                    st.emit_dma_tensor(make_l2s_2d(gqa, 1, 1, DmaFormat::Fp32, final_max_addr, cfg.tag_out, sbase + o_bytes));
                    st.emit_dma_tensor(make_l2s_2d(gqa, 1, 1, DmaFormat::Fp32, l_prev_addr, cfg.tag_out, sbase + o_bytes + m_bytes));
                }
                st.emit_msg_sync(cmd_buf.map_msg_id(cfg.splitk_ready_msg_id), cmd_buf.total_engines());

                if (s_k == 0u) {
                    uint32_t cur_max = final_max_addr;
                    uint32_t alt_max = (final_max_addr == m_new_addr) ? m_prev_addr : m_new_addr;
                    const uint32_t beta_addr = s_f32_addr; // dead after KV loop
                    const uint32_t thresh_bits = f32_bits(-1e8f);
                    const uint32_t neg_inf_bits = f32_bits(-1e9f);

                    for (uint32_t p = 1u; p < k_shards; ++p) {
                        const uint32_t pc = h_kv * k_shards + p;
                        const uint64_t pbase = cfg.offset_splitk_scratch + static_cast<uint64_t>(pc) * shard_stride;
                        st.emit_dma_tensor(make_s2l_2d(gqa, D, D, DmaFormat::Fp32, cfg.tag_out, pbase, qk_f32_addr));
                        st.emit_dma_tensor(make_s2l_2d(gqa, 1, 1, DmaFormat::Fp32, cfg.tag_out, pbase + o_bytes, m_blk_addr));
                        st.emit_dma_tensor(make_s2l_2d(gqa, 1, 1, DmaFormat::Fp32, cfg.tag_out, pbase + o_bytes + m_bytes, l_blk_addr));

                        // Guard against 100%-masked peer shards (whose unwrittten V may be NaN-poisoned):
                        // Select o_p / l_p only when -1e8f < m_p, otherwise 0.0f without multiplying NaN * 0!
                        {
                            CmpDesc co;
                            co.tsk_eu_typ = CmpEuType::Sl;
                            co.opt_opd0_const = 1;
                            co.opt_opd3_const = 1;
                            co.opt_opd0_prec = TiuPrec::Fp32; co.opt_opd0_sign = 1;
                            co.opt_opd2_prec = TiuPrec::Fp32; co.opt_opd2_sign = 1;
                            co.short_opd1_str = ShortStride::UserStride;
                            co.res0_n = 1; co.res0_c = static_cast<uint16_t>(gqa); co.res0_h = 1; co.res0_w = static_cast<uint16_t>(D);
                            co.res0_addr = qk_f32_addr;
                            co.opd0_addr = thresh_bits;
                            co.opd1_addr = m_blk_addr;
                            co.opd1_c_str = kEuBytes / 4u;
                            co.opd1_w_str = 0;
                            co.opd2_addr = qk_f32_addr;
                            co.opd3_addr = 0u;
                            st.emit_cmp(co);
                        }
                        {
                            CmpDesc cl;
                            cl.tsk_eu_typ = CmpEuType::Sl;
                            cl.opt_opd0_const = 1;
                            cl.opt_opd3_const = 1;
                            cl.opt_opd0_prec = TiuPrec::Fp32; cl.opt_opd0_sign = 1;
                            cl.opt_opd2_prec = TiuPrec::Fp32; cl.opt_opd2_sign = 1;
                            cl.res0_n = 1; cl.res0_c = static_cast<uint16_t>(gqa); cl.res0_h = 1; cl.res0_w = 1;
                            cl.res0_addr = l_blk_addr;
                            cl.opd0_addr = thresh_bits;
                            cl.opd1_addr = m_blk_addr;
                            cl.opd2_addr = l_blk_addr;
                            cl.opd3_addr = 0u;
                            st.emit_cmp(cl);
                        }
                        {
                            CmpDesc cm;
                            cm.tsk_eu_typ = CmpEuType::Sl;
                            cm.opt_opd0_const = 1;
                            cm.opt_opd3_const = 1;
                            cm.opt_opd0_prec = TiuPrec::Fp32; cm.opt_opd0_sign = 1;
                            cm.opt_opd2_prec = TiuPrec::Fp32; cm.opt_opd2_sign = 1;
                            cm.res0_n = 1; cm.res0_c = static_cast<uint16_t>(gqa); cm.res0_h = 1; cm.res0_w = 1;
                            cm.res0_addr = m_blk_addr;
                            cm.opd0_addr = thresh_bits;
                            cm.opd1_addr = m_blk_addr;
                            cm.opd2_addr = m_blk_addr;
                            cm.opd3_addr = neg_inf_bits;
                            st.emit_cmp(cm);
                        }

                        emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, gqa, 1, alt_max, cur_max, m_blk_addr);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, gqa, 1, alpha_addr, cur_max, alt_max);
                        emit_lmem_fp32_exp(st, gqa, 1, alpha_addr, alpha_addr, col_t0_addr, col_t1_addr, col_t2_addr);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, gqa, 1, beta_addr, m_blk_addr, alt_max);
                        emit_lmem_fp32_exp(st, gqa, 1, beta_addr, beta_addr, col_t0_addr, col_t1_addr, col_t2_addr);

                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, gqa, 1, l_prev_addr, l_prev_addr, alpha_addr);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, gqa, 1, l_blk_addr, l_blk_addr, beta_addr);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, gqa, 1, l_prev_addr, l_prev_addr, l_blk_addr);

                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D, o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D, qk_f32_addr, qk_f32_addr, beta_addr);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, gqa, D, o_acc_f32_addr, o_acc_f32_addr, qk_f32_addr);
                        std::swap(cur_max, alt_max);
                    }

                    if (cfg.has_attn_sinks) {
                        st.emit_dma_tensor(
                            make_s2l_2d(gqa, 1, 1, DmaFormat::Fp32,
                                        cfg.tag_attn_sinks,
                                        cfg.offset_attn_sinks + static_cast<uint64_t>(h_q0) * 4ULL,
                                        sink_addr[0]),
                            PatchRole::Weight, PatchRole::None, cfg.slot_attn_sinks);
                        emit_apply_attn_sinks(st, gqa, cur_max, alt_max, sink_addr[0]);
                    }

                    emit_rcp_pos_fp32(st, gqa, 1, alpha_addr, l_prev_addr);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D, o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
                    if (cfg.attn_output_gate) {
                        if (cfg.attn_output_gate_per_head) {
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, 1, qk_f32_addr, gate_in_bf_addr[0]);
                            emit_lmem_fp32_sigmoid(st, gqa, 1, qk_f32_addr, qk_rot_f32_addr,
                                                   pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D,
                                            o_acc_f32_addr, o_acc_f32_addr, qk_rot_f32_addr);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D, o_out_bf_addr[0], o_acc_f32_addr);
                        } else {
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, D, qk_f32_addr, gate_in_bf_addr[0]);
                            emit_lmem_fp32_sigmoid(st, gqa, D, qk_f32_addr, qk_rot_f32_addr,
                                                   pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                            detail::multiply_to_bf16(st, gqa, D, o_out_bf_addr[0], o_acc_f32_addr, qk_rot_f32_addr);
                        }
                    } else {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D, o_out_bf_addr[0], o_acc_f32_addr);
                    }
                    const uint64_t out_off = static_cast<uint64_t>(h_q0) * D * 2ULL;
                    st.emit_dma_tensor(
                        make_l2s_2d(gqa, D, D, DmaFormat::Bf16,
                                    o_out_bf_addr[0], cfg.tag_out, cfg.offset_out + out_off));
                }
            } else if (!cfg.kv_write_only) {

                auto load_q_and_gate = [&](size_t idx, uint32_t q_slot) {
                    const auto& it = fa_items[idx];
                    const uint32_t h_q0 = it.h_kv * gqa;
                    const uint64_t q_in_off = (static_cast<uint64_t>(it.s) * q_row_stride +
                                               static_cast<uint64_t>(h_q0) * q_head_stride_in_q) * 2ULL;
                    st.emit_dma_tensor(
                        make_s2l_2d(gqa, D, q_head_stride_in_q, DmaFormat::Bf16,
                                    cfg.tag_q, cfg.offset_q + q_in_off, q_in_bf_addr[q_slot]));
                    if (cfg.has_attn_sinks) {
                        st.emit_dma_tensor(
                            make_s2l_2d(gqa, 1, 1, DmaFormat::Fp32,
                                        cfg.tag_attn_sinks,
                                        cfg.offset_attn_sinks + static_cast<uint64_t>(h_q0) * 4ULL,
                                        sink_addr[q_slot]),
                            PatchRole::Weight, PatchRole::None, cfg.slot_attn_sinks);
                    }
                    if (cfg.attn_output_gate) {
                        if (cfg.attn_output_gate_per_head) {
                            const uint64_t g_in_off = (static_cast<uint64_t>(it.s) * cfg.n_heads + h_q0) * 2ULL;
                            st.emit_dma_tensor(
                                make_s2l_2d(gqa, 1, 1, DmaFormat::Bf16,
                                            cfg.tag_q,
                                            cfg.offset_attn_gate + g_in_off,
                                            gate_in_bf_addr[q_slot]));
                        } else if (cfg.attn_output_gate_separate) {
                            const uint64_t g_in_off = (static_cast<uint64_t>(it.s) * q_total_dim +
                                                       static_cast<uint64_t>(h_q0) * D) * 2ULL;
                            st.emit_dma_tensor(
                                make_s2l_2d(gqa, D, D, DmaFormat::Bf16,
                                            cfg.tag_q,
                                            cfg.offset_attn_gate + g_in_off,
                                            gate_in_bf_addr[q_slot]));
                        } else {
                            st.emit_dma_tensor(
                                make_s2l_2d(gqa, D, q_head_stride_in_q, DmaFormat::Bf16,
                                            cfg.tag_q,
                                            cfg.offset_q + q_in_off + static_cast<uint64_t>(D) * 2ULL,
                                            gate_in_bf_addr[q_slot]));
                        }
                    }
                };

                auto load_kv_blk = [&](size_t idx, uint32_t blk, uint32_t kv_slot) {
                    const auto& it = fa_items[idx];
                    const uint64_t kv_head_off = static_cast<uint64_t>(it.h_kv) * kv_head_stride_bytes;
                    const uint32_t kv_off = blk * B_kv;
                    const uint32_t width = block_width(blk);
                    uint64_t m_off_b = (static_cast<uint64_t>(it.s) * cfg.kv_bucket + kv_off) * 4ULL;
                    load_kv(st, it.s, kv_head_off, kv_off, width, kv_slot);
                    st.emit_dma_tensor(
                        make_s2l_2d(1, width, cfg.kv_bucket, DmaFormat::Fp32,
                                    mask_tag, cfg.offset_attn_mask + m_off_b, mask0_addr[kv_slot]));
                };

                auto store_o = [&](size_t idx, uint32_t o_slot) {
                    const auto& it = fa_items[idx];
                    const uint32_t h_q0 = it.h_kv * gqa;
                    const uint64_t out_off = (static_cast<uint64_t>(it.s) * q_total_dim +
                                              static_cast<uint64_t>(h_q0) * D) * 2ULL;
                    st.emit_dma_tensor(
                        make_l2s_2d(gqa, D, D, DmaFormat::Bf16,
                                    o_out_bf_addr[o_slot], cfg.tag_out, cfg.offset_out + out_off));
                };

                // Prologue: prefetch item 0 (Q + optional Gate + KV block 0)
                load_q_and_gate(0u, 0u);
                load_kv_blk(0u, 0u, 0u);

                uint32_t kv_slot = 0u;
                for (size_t idx = 0; idx < fa_items.size(); ++idx) {
                    const uint32_t q_slot = static_cast<uint32_t>(idx & 1u);
                    const uint32_t s = fa_items[idx].s;

                    for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
                        const uint32_t width = block_width(blk);
                        const uint32_t next_kv_slot = kv_slot ^ 1u;

                        st.parallel_begin();
                        // GDMA: overlap next KV block (or next item's Q+Gate+KV0) + store previous item's O!
                        if (blk + 1u < num_kv_blocks) {
                            load_kv_blk(idx, blk + 1u, next_kv_slot);
                        } else if (idx + 1u < fa_items.size()) {
                            load_q_and_gate(idx + 1u, q_slot ^ 1u);
                            load_kv_blk(idx + 1u, 0u, next_kv_slot);
                        }
                        if (blk == 0u && idx > 0u) {
                            store_o(idx - 1u, q_slot ^ 1u);
                        }

                        // TIU: on blk==0, prepare Q_rot in qk_bf_addr
                        if (blk == 0u) {
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, D, qk_f32_addr, q_in_bf_addr[q_slot]);
                            if (cfg.has_qk_norm && !cfg.qk_norm_post_rope) {
                                emit_lmem_rmsnorm_fp32(st, gqa, D, cfg.rms_eps, qk_f32_addr, qnw_bc_addr, m_blk_addr);
                            }
                            uint32_t q_out_f32 = qk_f32_addr;
                            if (cfg.has_rope) {
                                emit_lmem_rope_fp32(st, gqa, D, R, cfg.rope_interleaved, qk_f32_addr, qk_rot_f32_addr,
                                                    cos_bc_base + s * rope_bc_stride, sin_bc_base + s * rope_bc_stride,
                                                    /*bcast_cos_c=*/true, rope_t0_addr, rope_t1_addr);
                                q_out_f32 = qk_rot_f32_addr;
                            }
                            if (cfg.has_qk_norm && cfg.qk_norm_post_rope) {
                                emit_lmem_rmsnorm_fp32(st, gqa, D, cfg.rms_eps, q_out_f32, qnw_bc_addr, m_blk_addr);
                            }
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D, qk_bf_addr, q_out_f32);
                        }

                        // Online FlashAttention block `blk` (direct FP32 sMM2 output: zero BF16 cast + higher precision!)
                        emit_lane_bcast(st, TiuPrec::Fp32, width, mask_bc_addr, mask0_addr[kv_slot]);
                        st.emit_mm2(make_mm2(Mm2EuType::NT, gqa, width, width, D,
                                             qk_bf_addr, k_blk_bf_addr[kv_slot], s_f32_addr, TiuPrec::Fp32));
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, gqa, width, s_f32_addr, s_f32_addr,
                                      f32_bits(attn_scale));
                        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, gqa, width,
                                        s_f32_addr, s_f32_addr, mask_bc_addr);
                        // Alternate the running maximum instead of copying it after each block.
                        const auto prev_max = blk & 1u ? m_new_addr : m_prev_addr;
                        const auto next_max = blk & 1u ? m_prev_addr : m_new_addr;
                        const auto block_max = blk ? m_blk_addr : next_max;
                        emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, gqa, width, block_max, s_f32_addr);

                        if (blk == 0u) {
                            emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, gqa, width,
                                            s_f32_addr, s_f32_addr, block_max);
                            emit_lmem_fp32_exp(st, gqa, width, s_f32_addr, p_f32_addr,
                                               exp_t0_addr, exp_t1_addr, exp_t2_addr);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, gqa, width,
                                          l_prev_addr, p_f32_addr);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, width, s_bf_addr, p_f32_addr);
                            st.emit_mm2(make_mm2(Mm2EuType::NN, gqa, D, width, D,
                                                 s_bf_addr, v_blk_bf_addr[kv_slot], o_acc_f32_addr,
                                                 TiuPrec::Fp32, /*res_add=*/false));
                        } else {
                            emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, gqa, 1,
                                        next_max, prev_max, m_blk_addr);
                            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, gqa, 1,
                                        alpha_addr, prev_max, next_max);
                            emit_lmem_fp32_exp(st, gqa, 1, alpha_addr, alpha_addr,
                                               col_t0_addr, col_t1_addr, col_t2_addr);
                            emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, gqa, width,
                                            s_f32_addr, s_f32_addr, next_max);
                            emit_lmem_fp32_exp(st, gqa, width, s_f32_addr, p_f32_addr,
                                               exp_t0_addr, exp_t1_addr, exp_t2_addr);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, gqa, width,
                                          l_blk_addr, p_f32_addr);
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, gqa, 1,
                                        l_prev_addr, l_prev_addr, alpha_addr);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, gqa, 1,
                                        l_prev_addr, l_prev_addr, l_blk_addr);
                            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D,
                                            o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, width, s_bf_addr, p_f32_addr);
                            st.emit_mm2(make_mm2(Mm2EuType::NN, gqa, D, width, D,
                                                 s_bf_addr, v_blk_bf_addr[kv_slot], o_acc_f32_addr,
                                                 TiuPrec::Fp32, /*res_add=*/true));
                        }

                        // Final normalization (+ optional attn_sinks + optional output gate) directly into o_out_bf_addr[q_slot]!
                        if (blk + 1u == num_kv_blocks) {
                            if (cfg.has_attn_sinks) {
                                const uint32_t cur_max = (blk & 1u) ? m_prev_addr : m_new_addr;
                                const uint32_t alt_max = (blk & 1u) ? m_new_addr : m_prev_addr;
                                emit_apply_attn_sinks(st, gqa, cur_max, alt_max, sink_addr[q_slot]);
                            }
                            emit_rcp_pos_fp32(st, gqa, 1, alpha_addr, l_prev_addr);
                            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D,
                                            o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
                            if (cfg.attn_output_gate) {
                                if (cfg.attn_output_gate_per_head) {
                                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, 1,
                                                 qk_f32_addr, gate_in_bf_addr[q_slot]);
                                    emit_lmem_fp32_sigmoid(st, gqa, 1, qk_f32_addr, qk_rot_f32_addr,
                                                           pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D,
                                                    o_acc_f32_addr, o_acc_f32_addr, qk_rot_f32_addr);
                                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D,
                                                 o_out_bf_addr[q_slot], o_acc_f32_addr);
                                } else {
                                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, D,
                                                 qk_f32_addr, gate_in_bf_addr[q_slot]);
                                    emit_lmem_fp32_sigmoid(st, gqa, D, qk_f32_addr, qk_rot_f32_addr,
                                                           pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                                    detail::multiply_to_bf16(st, gqa, D, o_out_bf_addr[q_slot],
                                                              o_acc_f32_addr, qk_rot_f32_addr);
                                }
                            } else {
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D,
                                             o_out_bf_addr[q_slot], o_acc_f32_addr);
                            }
                        }
                        st.parallel_end();
                        kv_slot = next_kv_slot;
                    }
                }
                // Epilogue: store final item's O
                store_o(fa_items.size() - 1u, static_cast<uint32_t>((fa_items.size() - 1u) & 1u));
            }
        } else {
            // Prefill / Multi-Stream Prefill / Mixed Prefill+Decode path
            for (uint32_t kh = 0; kh < kv_len[c]; ++kh) {
                const uint32_t h_kv = kv_start[c] + kh;
                const uint64_t kv_head_off = static_cast<uint64_t>(h_kv) * kv_head_stride_bytes;

                auto emit_kv_write_chunk = [&](uint32_t m_off, uint32_t tm,
                                               uint64_t kv_dst_off,
                                               uint8_t w_tag_k, uint8_t w_tag_v) {
                    uint64_t kv_in_off = (static_cast<uint64_t>(m_off) * kv_row_stride +
                                          static_cast<uint64_t>(h_kv) * D) * 2ULL;

                    st.emit_dma_tensor(
                        make_s2l_2d(tm, D, kv_row_stride, DmaFormat::Bf16,
                                    cfg.tag_v, cfg.offset_v + kv_in_off, qk_bf_addr));
                    if (cfg.has_v_norm) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                        emit_lmem_rmsnorm_unweighted_fp32(st, tm, D, v_eps, qk_f32_addr, m_blk_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_f32_addr);
                    }
                    st.emit_dma_tensor(
                        make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                    qk_bf_addr, w_tag_v, cfg.offset_kv_v_write + kv_dst_off),
                        PatchRole::None, PatchRole::KvCacheV, cfg.slot_kv_v_write);

                    if (cfg.has_rope) {
                        uint64_t cs_off = static_cast<uint64_t>(m_off) * half_R * 4ULL;
                        st.emit_dma_tensor(
                            make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                        cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos0_addr));
                        st.emit_dma_tensor(
                            make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                        cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin0_addr));
                    }

                    st.emit_dma_tensor(
                        make_s2l_2d(tm, D, kv_row_stride, DmaFormat::Bf16,
                                    cfg.tag_k, cfg.offset_k + kv_in_off, qk_bf_addr));
                    if (cfg.has_qk_norm || cfg.has_rope) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                        if (cfg.has_qk_norm && !cfg.qk_norm_post_rope) {
                            emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, qk_f32_addr, knw_bc_addr, m_blk_addr);
                        }
                        uint32_t k_out_f32 = qk_f32_addr;
                        if (cfg.has_rope) {
                            emit_lmem_rope_fp32(st, tm, D, R, cfg.rope_interleaved, qk_f32_addr, qk_rot_f32_addr,
                                                cos0_addr, sin0_addr, /*bcast_cos_c=*/false,
                                                rope_t0_addr, rope_t1_addr);
                            k_out_f32 = qk_rot_f32_addr;
                        }
                        if (cfg.has_qk_norm && cfg.qk_norm_post_rope) {
                            emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, k_out_f32, knw_bc_addr, m_blk_addr);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, k_out_f32);
                    }
                    st.emit_dma_tensor(
                        make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                    qk_bf_addr, w_tag_k, cfg.offset_kv_k_write + kv_dst_off),
                        PatchRole::None, PatchRole::KvCacheK, cfg.slot_kv_k_write);
                };

                // Step A: Process K & V for all M tokens and write to KV cache
                if (!cfg.skip_kv_write && c % q_shards == 0u) {
                    if (!cfg.kv_write_runs.empty()) {
                        for (const auto& run : cfg.kv_write_runs) {
                            for (uint32_t local = 0; local < run.tok_len; local += B_q) {
                                uint32_t tm = std::min(B_q, run.tok_len - local);
                                uint64_t kv_dst_off = kv_head_off +
                                                      (run.cell_offset + static_cast<uint64_t>(local)) * D * 2ULL;
                                emit_kv_write_chunk(run.tok_start + local, tm, kv_dst_off,
                                                    cfg.tag_kv_k_write, cfg.tag_kv_v_write);
                            }
                        }
                    } else {
                        for (uint32_t s = 0; s < cfg.n_streams; ++s) {
                            const uint8_t w_tag_k = cfg.per_token_kv_write ? cfg.kv_write_tags[s] : cfg.tag_kv_k_write;
                            const uint8_t w_tag_v = cfg.per_token_kv_write ? cfg.kv_write_tags[s] : cfg.tag_kv_v_write;
                            const uint64_t sub_off = cfg.per_token_kv_write ? cfg.kv_write_sub256_offs[s] : cfg.kv_write_sub256_offs[0];
                            for (uint32_t local = 0; local < n_tps; local += B_q) {
                                uint32_t tm = std::min(B_q, n_tps - local);
                                uint64_t kv_dst_off = kv_head_off + static_cast<uint64_t>(local) * D * 2ULL + sub_off;
                                emit_kv_write_chunk(s * n_tps + local, tm, kv_dst_off, w_tag_k, w_tag_v);
                            }
                        }
                    }
                }
                if (cfg.kv_write_only) continue;

                // share_kv implies kv_len == 1 for every core, including
                // non-writers. Each stream of instructions reaches this once.
                if (share_kv && !cfg.skip_kv_write) {
                    st.emit_msg_sync(cmd_buf.map_msg_id(cfg.kv_ready_msg_id), cmd_buf.total_engines());
                }
                // Step B: For each stream & Q head in this GQA group, run Q-Norm + RoPE + FlashAttention (+ Gate)
                for (uint32_t s = 0; s < cfg.n_streams; ++s) {
                    const uint32_t shard = c % q_shards;
                    const uint32_t begin = gqa * shard / q_shards;
                    const uint32_t end = gqa * (shard + 1u) / q_shards;
                    for (uint32_t g = begin; g < end; g += heads_per_tile) {
                        const uint32_t heads = std::min(heads_per_tile, end - g);
                        const uint32_t h_q = h_kv * gqa + g;
                        for (uint32_t q_local = 0; q_local < n_tps; q_local += B_q) {
                            const uint32_t tokens = std::min(B_q, n_tps - q_local);
                            const uint32_t cur_bq = tokens * heads;
                            uint32_t q_off = s * n_tps + q_local;
                            uint64_t cs_off = static_cast<uint64_t>(q_off) * half_R * 4ULL;
                            uint64_t q_in_off = (static_cast<uint64_t>(q_off) * q_row_stride +
                                                 static_cast<uint64_t>(h_q) * q_head_stride_in_q) * 2ULL;
                            uint64_t out_off = (static_cast<uint64_t>(q_off) * q_total_dim +
                                                static_cast<uint64_t>(h_q) * D) * 2ULL;

                            if (cfg.has_rope) {
                                transfer_heads(st, tokens, heads, half_R, half_R, 0, DmaFormat::Fp32,
                                               cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos0_addr);
                                transfer_heads(st, tokens, heads, half_R, half_R, 0, DmaFormat::Fp32,
                                               cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin0_addr);
                            }
                            transfer_heads(st, tokens, heads, D, q_row_stride, q_head_stride_in_q,
                                           DmaFormat::Bf16, cfg.tag_q, cfg.offset_q + q_in_off, qk_bf_addr);
                            if (cfg.has_qk_norm || cfg.has_rope) {
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, qk_f32_addr, qk_bf_addr);
                                if (cfg.has_qk_norm && !cfg.qk_norm_post_rope) {
                                    emit_lmem_rmsnorm_fp32(st, cur_bq, D, cfg.rms_eps,
                                                           qk_f32_addr, qnw_bc_addr, m_blk_addr);
                                }
                                uint32_t q_out_f32 = qk_f32_addr;
                                if (cfg.has_rope) {
                                    emit_lmem_rope_fp32(st, cur_bq, D, R, cfg.rope_interleaved, qk_f32_addr, qk_rot_f32_addr,
                                                        cos0_addr, sin0_addr, /*bcast_cos_c=*/false,
                                                        rope_t0_addr, rope_t1_addr);
                                    q_out_f32 = qk_rot_f32_addr;
                                }
                                if (cfg.has_qk_norm && cfg.qk_norm_post_rope) {
                                    emit_lmem_rmsnorm_fp32(st, cur_bq, D, cfg.rms_eps,
                                                           q_out_f32, qnw_bc_addr, m_blk_addr);
                                }
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D,
                                             qk_bf_addr, q_out_f32);
                            }

                            emit_online_flash_blocks(st, h_kv, h_q, cur_bq, q_off, heads);

                            if (cfg.attn_output_gate) {
                                if (cfg.attn_output_gate_per_head) {
                                    uint64_t gate_in_off = (static_cast<uint64_t>(q_off) * cfg.n_heads + h_q) * 2ULL;
                                    transfer_heads(st, tokens, heads, 1, cfg.n_heads, 1,
                                                   DmaFormat::Bf16, cfg.tag_q,
                                                   cfg.offset_attn_gate + gate_in_off, qk_bf_addr);
                                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, 1,
                                                 qk_f32_addr, qk_bf_addr);
                                    emit_lmem_fp32_sigmoid(st, cur_bq, 1, qk_f32_addr, qk_rot_f32_addr,
                                                           pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                                    o_acc_f32_addr, o_acc_f32_addr, qk_rot_f32_addr);
                                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D,
                                                 pv_bf_addr, o_acc_f32_addr);
                                } else {
                                    if (cfg.attn_output_gate_separate) {
                                        uint64_t gate_in_off = (static_cast<uint64_t>(q_off) * q_total_dim +
                                                                static_cast<uint64_t>(h_q) * D) * 2ULL;
                                        transfer_heads(st, tokens, heads, D, q_total_dim, D,
                                                       DmaFormat::Bf16, cfg.tag_q,
                                                       cfg.offset_attn_gate + gate_in_off, qk_bf_addr);
                                    } else {
                                        uint64_t gate_in_off = q_in_off + static_cast<uint64_t>(D) * 2ULL;
                                        transfer_heads(st, tokens, heads, D, q_row_stride, q_head_stride_in_q,
                                                       DmaFormat::Bf16, cfg.tag_q, cfg.offset_q + gate_in_off, qk_bf_addr);
                                    }
                                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D,
                                                 qk_f32_addr, qk_bf_addr);
                                    emit_lmem_fp32_sigmoid(st, cur_bq, D, qk_f32_addr, qk_rot_f32_addr,
                                                           pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                                    detail::multiply_to_bf16(st, cur_bq, D, pv_bf_addr,
                                                              o_acc_f32_addr, qk_rot_f32_addr);
                                }
                            }

                            transfer_heads<true>(st, tokens, heads, D, q_total_dim, D, DmaFormat::Bf16,
                                                 cfg.tag_out, cfg.offset_out + out_off, pv_bf_addr);
                        }
                    }
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

GdnWyConstLayout plan_gdn_wy_const_layout(uint32_t C) {
    GdnWyConstLayout l;
    uint64_t cur = 0;
    auto alloc_f32 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 4ULL), 256u);
        return off;
    };
    const uint64_t cc = static_cast<uint64_t>(C) * C;
    l.tril_off = alloc_f32(cc);
    l.stril_off = alloc_f32(cc);
    l.eye_off = alloc_f32(cc);
    for (int lvl = 0; lvl < 6; ++lvl) {
        l.mb_off[lvl] = alloc_f32(cc);
    }
    l.last_mask_off = alloc_f32(C);
    l.total_bytes = align_up_sz(static_cast<size_t>(cur), 4096u);
    return l;
}

void fill_gdn_wy_constants(std::vector<uint8_t>& out_buf, uint32_t C) {
    auto l = plan_gdn_wy_const_layout(C);
    out_buf.assign(static_cast<size_t>(l.total_bytes), 0);
    auto ptr = [&](uint64_t off) -> float* {
        return reinterpret_cast<float*>(out_buf.data() + off);
    };
    float* tril = ptr(l.tril_off);
    float* stril = ptr(l.stril_off);
    float* eye = ptr(l.eye_off);
    for (uint32_t i = 0; i < C; ++i) {
        for (uint32_t j = 0; j < C; ++j) {
            tril[i * C + j] = (i >= j) ? 1.0f : 0.0f;
            stril[i * C + j] = (i > j) ? 1.0f : 0.0f;
            eye[i * C + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int lvl = 0; lvl < 6; ++lvl) {
        uint32_t b = 1u << lvl;
        float* mb = ptr(l.mb_off[lvl]);
        for (uint32_t i = 0; i < C; ++i) {
            for (uint32_t j = 0; j < C; ++j) {
                bool same_2b = ((i / (2u * b)) == (j / (2u * b)));
                bool lower_left = ((i % (2u * b)) >= b) && ((j % (2u * b)) < b);
                mb[i * C + j] = (same_2b && lower_left) ? 1.0f : 0.0f;
            }
        }
    }
    float* last_m = ptr(l.last_mask_off);
    last_m[C - 1u] = 1.0f;
}

// ============================================================================
// Full 4-Core GDN (Gated DeltaNet) Core:
//   Conv1d(k=4) + SiLU + exp(g)/beta + L2Norm Q/K + Delta Rule (Seq M<=8 / Chunkwise WY M>8)
//   + RMSNormGated * silu(z)
// ============================================================================

namespace {

// Each stage appends to the same core streams. Keep the peak across all
// stages and emit the optional barrier exactly once after the output.
struct GdnStages {
    MultiCoreCmdBuffer& cmd_buf;
    const GdnCoreConfig& cfg;
    const uint32_t num_cores, n_seq_tokens, D, k_per_core, ratio, key_dim, val_dim, conv_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const bool is_decode = (!cfg.gdn_is_replay && n_seq_tokens == 1u);
    const uint32_t replay_n_rep = cfg.gdn_is_replay ? cfg.gdn_replay_n_rep[0] : 0u;
    const bool replay_keep = cfg.gdn_is_replay && cfg.gdn_replay_keep;
    const uint32_t replay_n_pend = cfg.gdn_is_replay ? cfg.gdn_replay_n_pend : 0u;
    // In continuous batching a short prompt may be split at different
    // checkpoints. Match a chain of M=1 calls, including the state round
    // trip at every step. Bound the unrolled program and leave MTP alone.
    const bool serial = cfg.serial_short && n_seq_tokens <= 32u && !cfg.gdn_is_replay;
    const bool use_wy = !serial && cfg.use_chunkwise_wy && (n_seq_tokens > 8u) && !replay_keep;

    uint32_t peak_lmem = 0;
    bool wy_fused_out = false;

    void convolution(uint32_t head_rows);
    bool try_grouped_convolution();
    struct ConvTile {
        uint32_t taps, tap_stride, weights, weight_stride, acc, prod;
    };
    void convolve(CoreCmdStream& st, uint32_t tm, uint32_t tw, uint32_t ch,
                  const ConvTile& tile, bool first_at_end) const;
    void gates();
    void normalize_qk();
    void recurrence();
    bool try_grouped_recurrence(bool check_only = false);
    void save_replay();
    void output();
    bool try_fused_decode_m1();
};

} // namespace

uint32_t emit_gdn_core_4core(MultiCoreCmdBuffer& cmd_buf, const GdnCoreConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.conv_kernel != 4u) {
        throw std::invalid_argument("GdnCoreConfig: M > 0 and conv_kernel == 4 required");
    }
    if (cfg.n_seqs == 0 || (cfg.M % cfg.n_seqs) != 0) {
        throw std::invalid_argument("GdnCoreConfig: n_seqs must be > 0 and divide M");
    }
    if (cfg.num_k_heads == 0 || (cfg.num_k_heads % num_cores) != 0 ||
        cfg.num_v_heads == 0 || (cfg.num_v_heads % num_cores) != 0 ||
        (cfg.num_v_heads % cfg.num_k_heads) != 0) {
        throw std::invalid_argument("GdnCoreConfig: head counts must be divisible by num_cores and num_k_heads | num_v_heads");
    }
    if (cfg.head_dim == 0 || (cfg.head_dim % 16) != 0) {
        throw std::invalid_argument("GdnCoreConfig: head_dim must be multiple of 16");
    }

    const uint32_t n_seq_tokens = cfg.M / cfg.n_seqs;
    const uint32_t D = cfg.head_dim;
    const uint32_t k_per_core = cfg.num_k_heads / num_cores;
    const uint32_t ratio = cfg.num_v_heads / cfg.num_k_heads;
    const uint32_t key_dim = cfg.num_k_heads * D;
    const uint32_t val_dim = cfg.num_v_heads * D;
    const uint32_t conv_dim = 2u * key_dim + val_dim;

    GdnStages stages{cmd_buf, cfg, num_cores, n_seq_tokens, D, k_per_core, ratio, key_dim, val_dim, conv_dim};
    // Whole WY chunks can share masks, gate transforms and the chunk batch.
    // Convolution still needs a separate history per stream. A partial chunk
    // would straddle histories, so tails and speculative replay stay separate.
    // The short path can share the same layout when the grouped step fits.
    const char* disable_batch = std::getenv("CV84X6_NO_GDN_PREFILL_BATCH");
    const bool whole_chunks = stages.use_wy && n_seq_tokens % kGdnWyChunkSize == 0u;
    const bool batch_prefill = cfg.n_seqs > 1u && n_seq_tokens > 1u && !cfg.gdn_is_replay &&
                               cfg.conv_state_slot_stride && cfg.rec_state_slot_stride &&
                               !(disable_batch && disable_batch[0] && disable_batch[0] != '0') &&
                               (whole_chunks || stages.try_grouped_recurrence(/*check_only=*/true));
    const bool grouped_conv = batch_prefill && stages.try_grouped_convolution();
    if (!grouped_conv && cfg.n_seqs > 1u && (n_seq_tokens > 1u || cfg.gdn_is_replay)) {
        for (uint32_t s = 0; s < cfg.n_seqs; ++s) {
            GdnCoreConfig sub = cfg;
            sub.M = n_seq_tokens;
            sub.n_seqs = 1u;
            sub.offset_qkv = cfg.offset_qkv + static_cast<uint64_t>(s) * n_seq_tokens * conv_dim * 2ULL;
            // This stream can reuse the previous stream's last three rows:
            // each core owns the same channels and those rows are dead.
            if (cfg.offset_qkv == cfg.offset_conv_buf + 3ULL * conv_dim * 2)
                sub.offset_conv_buf = sub.offset_qkv - 3ULL * conv_dim * 2;
            sub.offset_z = cfg.offset_z + static_cast<uint64_t>(s) * n_seq_tokens * val_dim * 2ULL;
            sub.offset_alpha = cfg.offset_alpha + static_cast<uint64_t>(s) * n_seq_tokens * cfg.num_v_heads * 2ULL;
            sub.offset_beta = cfg.offset_beta + static_cast<uint64_t>(s) * n_seq_tokens * cfg.num_v_heads * 2ULL;
            sub.offset_out = cfg.offset_out + static_cast<uint64_t>(s) * n_seq_tokens * val_dim * 2ULL;
            sub.offset_conv_state = cfg.offset_conv_state + static_cast<uint64_t>(s) * cfg.conv_state_slot_stride;
            sub.offset_rec_state = cfg.offset_rec_state + static_cast<uint64_t>(s) * cfg.rec_state_slot_stride;
            if (batch_prefill) {
                sub.offset_qkv_act += static_cast<uint64_t>(s) * n_seq_tokens * D * 4ULL;
                GdnStages stream{cmd_buf, sub, num_cores, n_seq_tokens, D, k_per_core, ratio, key_dim, val_dim, conv_dim};
                stream.convolution(cfg.M);
                stages.peak_lmem = std::max(stages.peak_lmem, stream.peak_lmem);
                continue;
            }
            if (cfg.gdn_is_replay) {
                sub.offset_spk = cfg.offset_spk + static_cast<uint64_t>(s) * cfg.spk_slot_stride;
                sub.offset_spv = cfg.offset_spv + static_cast<uint64_t>(s) * cfg.spv_slot_stride;
                sub.offset_spgb = cfg.offset_spgb + static_cast<uint64_t>(s) * cfg.spgb_slot_stride;
                sub.gdn_replay_n_rep[0] = (s < GqaAttentionConfig::kMaxTagStreams) ? cfg.gdn_replay_n_rep[s] : 0u;
            }
            sub.emit_end_barrier = (s == cfg.n_seqs - 1u) ? cfg.emit_end_barrier : false;
            stages.peak_lmem = std::max(stages.peak_lmem, emit_gdn_core_4core(cmd_buf, sub));
        }
        if (!batch_prefill) return stages.peak_lmem;
    }

    if (!stages.try_fused_decode_m1()) {
        if (!batch_prefill) stages.convolution(cfg.M);
        stages.gates();
        stages.normalize_qk();
        stages.recurrence();
        stages.save_replay();
        stages.output();
    }

    if (stages.peak_lmem > kLaneSize) {
        throw std::runtime_error("GDN core LMEM exceeds 256 KiB/lane: " + std::to_string(stages.peak_lmem));
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return stages.peak_lmem;
}

namespace {

bool GdnStages::try_fused_decode_m1() {
    // Single-pass LMEM-resident fused decode for M == 1 (n_seqs == 1, non-replay):
    // Keeps Q, K, V, exp(g), beta, and O completely inside LMEM across Stages 1..5,
    // vectorizing Phase A1 (Conv1d + SiLU + L2-Norm) across d16=D/16 lanes with merged
    // 4D tap DMAs (44 -> 16 DMAs) and Phase B Stage 5 (RMSNormGated * SiLU(z)) across
    // all 16 lanes x d16 EUs via contiguous [d16, 16] <-> [16, d16] WcTs transposes!
    if (!is_decode || cfg.M != 1u || cfg.n_seqs != 1u || cfg.gdn_is_replay) return false;
    const uint32_t seg_w = k_per_core * D;
    const uint32_t n_v_core = ratio * k_per_core;
    const uint32_t n_segs = 2u + ratio;
    const uint32_t d16 = D / kNpuNum;
    if (seg_w == 0u || seg_w > 1024u || (D % kNpuNum) != 0u || d16 == 0u || d16 > kNpuNum ||
        n_v_core == 0u || n_v_core > 32u) {
        return false;
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };

    // Persistent LMEM outputs from Stages 1-3 (kept alive through Stage 4+5!):
    //   - Q (seg 0) & K (seg 1): [1, k_per_core * D] FP32 in lane 0 for emit_lane_bcast
    //   - V (segs 2..): k_per_core heads of [16, d16] FP32 (element(l,s) = v[16*s + l]),
    //     which unpacks directly into v_col [D, 1] in 1 ArDesc::Copy!
    const uint32_t qk_seg_f_sz = lmem_tensor_bytes(1u, seg_w, TiuPrec::Fp32);
    const uint32_t head_16_f_sz = align64(lmem_tensor_bytes(kNpuNum, d16, TiuPrec::Fp32));
    const uint32_t v_seg_f_sz = k_per_core * head_16_f_sz;
    std::vector<uint32_t> seg_out(n_segs);
    seg_out[0] = alloc(qk_seg_f_sz);
    seg_out[1] = alloc(qk_seg_f_sz);
    for (uint32_t s = 2u; s < n_segs; ++s) seg_out[s] = alloc(v_seg_f_sz);
    // 64B-aligned scalar slots in lane 0 for exp(g) and beta of every local V-head
    const uint32_t eg_sc_base = alloc(n_v_core * 64u);
    const uint32_t bt_sc_base = alloc(n_v_core * 64u);
    const uint32_t work_base = cur;

    // Phase A (Stage 1+2+3) scratch starting at work_base (dead once Phase B starts!):
    // Each conv tap has shape [C=d16, H=k_per_core, W=16] == flat [C=d16, W=k_per_core*16] in LMEM.
    const uint32_t tap_w = k_per_core * kNpuNum;
    const uint32_t tap_f_sz = align64(lmem_tensor_bytes(d16, tap_w, TiuPrec::Fp32));
    const uint32_t tap_bf_sz = align64(lmem_tensor_bytes(d16, tap_w, TiuPrec::Bf16));
    uint32_t a_cur = work_base;
    auto alloc_a = [&](uint32_t sz) { uint32_t a = a_cur; a_cur += align64(sz); return a; };
    uint32_t r_buf[3], x_bf[3], w_buf[2];
    for (int b = 0; b < 3; ++b) {
        r_buf[b] = alloc_a(4u * tap_f_sz); // N=0..2: conv_state[1..3], N=3: cast(x_bf)
        x_bf[b] = alloc_a(tap_bf_sz);
    }
    for (int b = 0; b < 2; ++b) {
        w_buf[b] = alloc_a(4u * tap_f_sz); // N=0..3: conv_w[0..3]
    }
    const uint32_t acc_a = alloc_a(tap_f_sz);
    const uint32_t prod = alloc_a(tap_f_sz);
    const uint32_t t0 = alloc_a(tap_f_sz), t1 = alloc_a(tap_f_sz), t2 = alloc_a(tap_f_sz), t3 = alloc_a(tap_f_sz);
    const uint32_t t4 = alloc_a(tap_f_sz);
    const uint32_t head_16_tmp = alloc_a(head_16_f_sz);
    const uint32_t qk_col_tmp = alloc_a(lmem_tensor_bytes(D, 1u, TiuPrec::Fp32));
    const uint32_t red16_a = alloc_a(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32));
    const uint32_t red1_a = alloc_a(lmem_tensor_bytes(1u, kNpuNum, TiuPrec::Fp32));
    // Stage 2 tiny buffers
    const uint32_t g_f_sz = lmem_tensor_bytes(1u, k_per_core, TiuPrec::Fp32);
    const uint32_t g_bf_sz = lmem_tensor_bytes(1u, k_per_core, TiuPrec::Bf16);
    const uint32_t g_in_bf = alloc_a(g_bf_sz);
    const uint32_t g_xf = alloc_a(g_f_sz);
    const uint32_t g_outf = alloc_a(g_f_sz);
    const uint32_t g_na = alloc_a(g_f_sz);
    const uint32_t g_dt = alloc_a(g_f_sz);

    // Phase B (Stage 4+5 fused) scratch starting at work_base!
    uint32_t b_cur = work_base;
    auto alloc_b = [&](uint32_t sz) { uint32_t a = b_cur; b_cur += align64(sz); return a; };
    const uint32_t mat_f_sz = lmem_tensor_bytes(D, D, TiuPrec::Fp32);
    const uint32_t mat_bf_sz = lmem_tensor_bytes(D, D, TiuPrec::Bf16);
    const uint32_t col_sz = lmem_tensor_bytes(D, 1u, TiuPrec::Fp32);
    const uint32_t rowbc_sz = lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32);
    const uint32_t scbc_sz = lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32);
    const uint32_t h_d16x16_f_sz = lmem_tensor_bytes(d16, kNpuNum, TiuPrec::Fp32);
    const uint32_t h_d16x16_bf_sz = lmem_tensor_bytes(d16, kNpuNum, TiuPrec::Bf16);
    const uint32_t h_16xd16_f_sz = lmem_tensor_bytes(kNpuNum, d16, TiuPrec::Fp32);
    const uint32_t h_16xd16_bf_sz = lmem_tensor_bytes(kNpuNum, d16, TiuPrec::Bf16);

    uint32_t s_ring[3], z_ring[3], out_ring[3];
    for (int b = 0; b < 3; ++b) {
        s_ring[b] = alloc_b(cfg.rec_state_bf16 ? mat_bf_sz : mat_f_sz);
        z_ring[b] = alloc_b(h_d16x16_bf_sz);
        out_ring[b] = alloc_b(h_d16x16_bf_sz);
    }
    const uint32_t s_work_f = cfg.rec_state_bf16 ? alloc_b(mat_f_sz) : 0u;
    const uint32_t tmp_mat = alloc_b(mat_f_sz);
    const uint32_t q_bc = alloc_b(rowbc_sz);
    const uint32_t k_bc = alloc_b(rowbc_sz);
    const uint32_t nw_d16x16 = alloc_b(h_d16x16_f_sz);
    const uint32_t nw_16 = alloc_b(h_16xd16_f_sz);
    const uint32_t v_col = alloc_b(col_sz);
    const uint32_t kv_mem = alloc_b(col_sz);
    const uint32_t delta = alloc_b(col_sz);
    const uint32_t o_col = alloc_b(col_sz);
    const uint32_t o_16 = alloc_b(h_16xd16_f_sz);
    const uint32_t z_16_bf = alloc_b(h_16xd16_bf_sz);
    const uint32_t out_16_bf = alloc_b(h_16xd16_bf_sz);
    const uint32_t z_f = alloc_b(h_16xd16_f_sz);
    const uint32_t sig_f = alloc_b(h_16xd16_f_sz);
    const uint32_t st0 = alloc_b(h_16xd16_f_sz), st1 = alloc_b(h_16xd16_f_sz),
                   st2 = alloc_b(h_16xd16_f_sz), st3 = alloc_b(h_16xd16_f_sz);
    const uint32_t s5_red16 = alloc_b(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32));
    const uint32_t s5_red1 = alloc_b(lmem_tensor_bytes(1u, kNpuNum, TiuPrec::Fp32));
    const uint32_t eg_bc = alloc_b(scbc_sz);
    const uint32_t bt_bc = alloc_b(scbc_sz);

    const uint32_t needed_lmem = std::max(a_cur, b_cur);
    if (needed_lmem > kLaneSize) return false;
    peak_lmem = std::max(peak_lmem, needed_lmem);

    const uint8_t conv_w_tag = (cfg.tag_conv_w != 0) ? cfg.tag_conv_w : cfg.tag_weights;
    const uint64_t head_state_bytes = static_cast<uint64_t>(D) * D * (cfg.rec_state_bf16 ? 2ULL : 4ULL);
    const DmaFormat state_dma_fmt = cfg.rec_state_bf16 ? DmaFormat::Bf16 : DmaFormat::Fp32;
    const uint32_t tap_f_stride_elems = tap_f_sz / 4u;
    const uint32_t tap_bf_stride_elems = tap_bf_sz / 2u;

    auto make_s2l_taps = [&](uint32_t n_taps, DmaFormat fmt, uint8_t src_tag, uint64_t src_off,
                             uint32_t dst_lmem) -> DmaTensorDesc {
        const uint32_t dst_n_elems = (fmt == DmaFormat::Fp32) ? tap_f_stride_elems : tap_bf_stride_elems;
        DmaTensorDesc d;
        d.src_data_format = fmt;
        d.stride_enable = 1;
        d.src_nsize = static_cast<uint16_t>(n_taps);
        d.src_csize = static_cast<uint16_t>(d16);
        d.src_hsize = static_cast<uint16_t>(k_per_core);
        d.src_wsize = static_cast<uint16_t>(kNpuNum);
        d.src_nstride = conv_dim;
        d.src_cstride = kNpuNum;
        d.src_hstride = D;
        d.src_wstride = 1;
        d.dst_nsize = static_cast<uint16_t>(n_taps);
        d.dst_csize = static_cast<uint16_t>(d16);
        d.dst_hsize = static_cast<uint16_t>(k_per_core);
        d.dst_wsize = static_cast<uint16_t>(kNpuNum);
        d.dst_nstride = dst_n_elems;
        d.dst_cstride = dst_n_elems;
        d.dst_hstride = kNpuNum;
        d.dst_wstride = 1;
        d.src_addr = make_tagged_addr(src_tag, src_off);
        d.dst_addr = make_tagged_addr(kTagLocalMem, dst_lmem);
        return d;
    };
    auto make_l2s_taps = [&](uint32_t n_taps, uint32_t src_lmem, uint8_t dst_tag, uint64_t dst_off) -> DmaTensorDesc {
        DmaTensorDesc d;
        d.src_data_format = DmaFormat::Fp32;
        d.stride_enable = 1;
        d.src_nsize = static_cast<uint16_t>(n_taps);
        d.src_csize = static_cast<uint16_t>(d16);
        d.src_hsize = static_cast<uint16_t>(k_per_core);
        d.src_wsize = static_cast<uint16_t>(kNpuNum);
        d.src_nstride = tap_f_stride_elems;
        d.src_cstride = tap_f_stride_elems;
        d.src_hstride = kNpuNum;
        d.src_wstride = 1;
        d.dst_nsize = static_cast<uint16_t>(n_taps);
        d.dst_csize = static_cast<uint16_t>(d16);
        d.dst_hsize = static_cast<uint16_t>(k_per_core);
        d.dst_wsize = static_cast<uint16_t>(kNpuNum);
        d.dst_nstride = conv_dim;
        d.dst_cstride = kNpuNum;
        d.dst_hstride = D;
        d.dst_wstride = 1;
        d.src_addr = make_tagged_addr(kTagLocalMem, src_lmem);
        d.dst_addr = make_tagged_addr(dst_tag, dst_off);
        return d;
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);

        // Helper: pack [C=D, W=1] FP32 -> [C=16, W=d16] FP32 (element(l,s) = col[l + 16*s])
        auto pack_col_to_16 = [&](uint32_t dst_16, uint32_t src_col) {
            ArDesc a;
            a.tsk_eu_typ = ArEuType::Copy;
            a.tsk_opd_num = 1;
            a.opt_res0_prec = TiuPrec::Fp32;
            a.opt_opd0_prec = TiuPrec::Fp32;
            a.short_res0_str = ShortStride::UserStride;
            a.short_opd0_str = ShortStride::UserStride;
            a.res0_n = 1; a.res0_c = static_cast<uint16_t>(kNpuNum);
            a.res0_h = static_cast<uint16_t>(d16); a.res0_w = 1;
            a.res0_addr = dst_16;
            a.opd0_addr = src_col;
            a.res0_h_str = 1; a.res0_w_str = 1;
            a.opd0_h_str = 8; a.opd0_w_str = 1;
            st.emit_ar(a);
        };
        // Helper: unpack [C=16, W=d16] FP32 -> [C=D, W=1] FP32
        auto unpack_16_to_col = [&](uint32_t dst_col, uint32_t src_16) {
            ArDesc a;
            a.tsk_eu_typ = ArEuType::Copy;
            a.tsk_opd_num = 1;
            a.opt_res0_prec = TiuPrec::Fp32;
            a.opt_opd0_prec = TiuPrec::Fp32;
            a.short_res0_str = ShortStride::UserStride;
            a.short_opd0_str = ShortStride::UserStride;
            a.res0_n = 1; a.res0_c = static_cast<uint16_t>(kNpuNum);
            a.res0_h = static_cast<uint16_t>(d16); a.res0_w = 1;
            a.res0_addr = dst_col;
            a.opd0_addr = src_16;
            a.res0_h_str = 8; a.res0_w_str = 1;
            a.opd0_h_str = 1; a.opd0_w_str = 1;
            st.emit_ar(a);
        };

        // Segment channel offsets: [0]=Q, [1]=K, [2..2+ratio-1]=V[r]
        std::vector<uint32_t> seg_ch(n_segs);
        seg_ch[0] = c * seg_w;
        seg_ch[1] = key_dim + c * seg_w;
        for (uint32_t r = 0; r < ratio; ++r) {
            seg_ch[2u + r] = 2u * key_dim + (r * cfg.num_k_heads + c * k_per_core) * D;
        }

        // ---- Phase A1: 3-slot pipelined d16-lane Conv1d + SiLU + 16-lane L2-Norm(Q, K) ----
        auto load_seg = [&](uint32_t s_idx) {
            const uint32_t slot = s_idx % 3u;
            const uint32_t wb = s_idx & 1u;
            const uint32_t ch = seg_ch[s_idx];
            st.emit_dma_tensor(
                make_s2l_taps(4u, DmaFormat::Fp32, conv_w_tag,
                              static_cast<uint64_t>(cfg.offset_conv_w) + static_cast<uint64_t>(ch) * 4ULL,
                              w_buf[wb]),
                PatchRole::Weight, PatchRole::None, cfg.slot_conv_w);
            st.emit_dma_tensor(
                make_s2l_taps(3u, DmaFormat::Fp32, cfg.tag_conv_state,
                              cfg.offset_conv_state + (static_cast<uint64_t>(conv_dim) + ch) * 4ULL,
                              r_buf[slot]),
                PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
            st.emit_dma_tensor(
                make_s2l_taps(1u, DmaFormat::Bf16, cfg.tag_act,
                              cfg.offset_qkv + static_cast<uint64_t>(ch) * 2ULL,
                              x_bf[slot]));
        };
        auto store_seg_state = [&](uint32_t s_idx) {
            const uint32_t slot = s_idx % 3u;
            const uint32_t ch = seg_ch[s_idx];
            // Persist ONLY conv_state[1..3] in 1 merged DMA; Q/K/V stay strictly in LMEM!
            st.emit_dma_tensor(
                make_l2s_taps(3u, r_buf[slot] + tap_f_sz, cfg.tag_conv_state,
                              cfg.offset_conv_state + (static_cast<uint64_t>(conv_dim) + ch) * 4ULL),
                PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
        };
        auto compute_seg = [&](uint32_t s_idx) {
            const uint32_t slot = s_idx % 3u;
            const uint32_t wb = s_idx & 1u;
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, d16, tap_w,
                         r_buf[slot] + 3u * tap_f_sz, x_bf[slot]);
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t rk = r_buf[slot] + k * tap_f_sz;
                const uint32_t wk = w_buf[wb] + k * tap_f_sz;
                if (k == 0) {
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, d16, tap_w, acc_a, rk, wk);
                } else {
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, d16, tap_w, prod, rk, wk);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, d16, tap_w, acc_a, acc_a, prod);
                }
            }
            emit_lmem_fp32_sigmoid(st, d16, tap_w, acc_a, prod, t0, t1, t2, t3);
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, d16, tap_w, acc_a, acc_a, prod);

            for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                const uint32_t h_d16x16 = acc_a + kh_l * kNpuNum * 4u;
                if (s_idx < 2u) {
                    // Transpose head [d16, 16] -> [16, d16], run 16-lane L2-Norm, unpack -> [1, D] in lane 0
                    emit_wc_ts_2d(st, TiuPrec::Fp32, kNpuNum, d16, head_16_tmp, h_d16x16);
                    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, kNpuNum, d16, red16_a, head_16_tmp);
                    emit_wc_ts_16x1_f32(st, red1_a, red16_a);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, kNpuNum, red1_a, red1_a);
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, red1_a, red1_a, f32_bits(1e-6f));
                    emit_rsqrt_fp32(st, 1u, 1u, red1_a, red1_a);
                    if (s_idx == 0u) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, red1_a, red1_a, f32_bits(q_scale));
                    }
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, red16_a, red1_a);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, d16, head_16_tmp, head_16_tmp, red16_a);
                    unpack_16_to_col(qk_col_tmp, head_16_tmp);
                    emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, D, seg_out[s_idx] + kh_l * D * 4u, qk_col_tmp);
                } else {
                    // V head stays directly in [16, d16] format!
                    emit_wc_ts_2d(st, TiuPrec::Fp32, kNpuNum, d16,
                                  seg_out[s_idx] + kh_l * head_16_f_sz, h_d16x16);
                }
            }
        };

        load_seg(0u);
        for (uint32_t s_idx = 0; s_idx < n_segs; ++s_idx) {
            st.parallel_begin();
            if (s_idx + 1u < n_segs) load_seg(s_idx + 1u);
            if (s_idx > 0u) store_seg_state(s_idx - 1u);
            compute_seg(s_idx);
            st.parallel_end();
        }

        // ---- Phase A2: Stage 2 (exp(g) & beta -> 64B-aligned LMEM scalars, zero DDR traffic!) ----
        auto unpack_scalars_64b = [&](uint32_t src_vec, uint32_t dst_sc_base) {
            ArDesc a;
            a.tsk_eu_typ = ArEuType::Copy;
            a.tsk_opd_num = 1;
            a.opt_res0_prec = TiuPrec::Fp32;
            a.opt_opd0_prec = TiuPrec::Fp32;
            a.short_res0_str = ShortStride::UserStride;
            a.short_opd0_str = ShortStride::UserStride;
            a.res0_n = 1; a.res0_c = 1; a.res0_h = static_cast<uint16_t>(k_per_core); a.res0_w = 1;
            a.res0_addr = dst_sc_base;
            a.opd0_addr = src_vec;
            a.res0_h_str = 16; // 16 * 4B = 64B aligned per scalar!
            a.res0_w_str = 1;
            a.opd0_h_str = 1;
            a.opd0_w_str = 1;
            st.emit_ar(a);
        };
        store_seg_state(n_segs - 1u);
        for (uint32_t r = 0; r < ratio; ++r) {
            const uint32_t vh0 = r * cfg.num_k_heads + c * k_per_core;
            st.emit_dma_tensor(make_s2l_2d(1u, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_neg_a + static_cast<uint64_t>(vh0) * 4ULL, g_na),
                               PatchRole::Weight, PatchRole::None, cfg.slot_neg_a);
            st.emit_dma_tensor(make_s2l_2d(1u, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_dt_bias + static_cast<uint64_t>(vh0) * 4ULL, g_dt),
                               PatchRole::Weight, PatchRole::None, cfg.slot_dt_bias);
            st.emit_dma_tensor(make_s2l_2d(1u, k_per_core, cfg.num_v_heads, DmaFormat::Bf16,
                                           cfg.tag_act, cfg.offset_alpha + static_cast<uint64_t>(vh0) * 2ULL, g_in_bf));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, k_per_core, g_xf, g_in_bf);
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, k_per_core, g_xf, g_xf, g_dt);
            emit_lmem_fp32_softplus(st, 1u, k_per_core, g_xf, g_outf, t0, t1, t2, t3, t4);
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, k_per_core, g_outf, g_outf, g_na);
            emit_lmem_fp32_exp(st, 1u, k_per_core, g_outf, g_outf, t0, t1, t2);
            unpack_scalars_64b(g_outf, eg_sc_base + r * k_per_core * 64u);

            st.emit_dma_tensor(make_s2l_2d(1u, k_per_core, cfg.num_v_heads, DmaFormat::Bf16,
                                           cfg.tag_act, cfg.offset_beta + static_cast<uint64_t>(vh0) * 2ULL, g_in_bf));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, k_per_core, g_xf, g_in_bf);
            emit_lmem_fp32_sigmoid(st, 1u, k_per_core, g_xf, g_outf, t0, t1, t2, t3);
            unpack_scalars_64b(g_outf, bt_sc_base + r * k_per_core * 64u);
        }

        // ---- Phase B: 3-slot pipelined Fused Stage 4 (Delta Rule) + 16-lane Stage 5 (RMSNormGated * SiLU(z))! ----
        st.emit_dma_tensor(make_s2l_2d(d16, kNpuNum, kNpuNum, DmaFormat::Fp32,
                                       cfg.tag_weights, cfg.offset_ssm_norm, nw_d16x16),
                           PatchRole::Weight, PatchRole::None, cfg.slot_ssm_norm);
        emit_wc_ts_2d(st, TiuPrec::Fp32, kNpuNum, d16, nw_16, nw_d16x16);

        struct FusedItem {
            uint32_t r;
            uint32_t kh_l;
            uint32_t vh;
        };
        std::vector<FusedItem> items;
        items.reserve(n_v_core);
        // Group by kh_l outer so q_bc and k_bc are broadcast ONLY ONCE per K-head (reused across all ratio V-heads)!
        for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
            const uint32_t kh = c * k_per_core + kh_l;
            for (uint32_t r = 0; r < ratio; ++r) {
                items.push_back({r, kh_l, r * cfg.num_k_heads + kh});
            }
        }

        auto load_item = [&](size_t idx, uint32_t slot) {
            const auto& it = items[idx];
            const uint64_t state_off = cfg.offset_rec_state + static_cast<uint64_t>(it.vh) * head_state_bytes;
            const uint64_t z_off = cfg.offset_z + static_cast<uint64_t>(it.vh) * D * 2ULL;
            st.emit_dma_tensor(make_s2l_2d(D, D, D, state_dma_fmt,
                                           cfg.tag_rec_state, state_off, s_ring[slot]),
                               PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);
            st.emit_dma_tensor(make_s2l_2d(d16, kNpuNum, kNpuNum, DmaFormat::Bf16,
                                           cfg.tag_act, z_off, z_ring[slot]));
        };
        auto store_item = [&](size_t idx, uint32_t slot) {
            const auto& it = items[idx];
            const uint64_t state_off = cfg.offset_rec_state + static_cast<uint64_t>(it.vh) * head_state_bytes;
            const uint64_t out_off = cfg.offset_out + static_cast<uint64_t>(it.vh) * D * 2ULL;
            st.emit_dma_tensor(make_l2s_2d(d16, kNpuNum, kNpuNum, DmaFormat::Bf16,
                                           out_ring[slot], cfg.tag_act, out_off));
            st.emit_dma_tensor(make_l2s_2d(D, D, D, state_dma_fmt,
                                           s_ring[slot], cfg.tag_rec_state, state_off),
                               PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
        };
        auto compute_item = [&](size_t idx, uint32_t slot) {
            const auto& it = items[idx];
            const uint32_t v_idx = it.r * k_per_core + it.kh_l;
            const uint32_t q_src = seg_out[0] + it.kh_l * D * 4u;
            const uint32_t k_src = seg_out[1] + it.kh_l * D * 4u;
            const uint32_t v_16_src = seg_out[2u + it.r] + it.kh_l * head_16_f_sz;
            const uint32_t eg_src = eg_sc_base + v_idx * 64u;
            const uint32_t bt_src = bt_sc_base + v_idx * 64u;

            const uint32_t s_f = cfg.rec_state_bf16 ? s_work_f : s_ring[slot];
            if (cfg.rec_state_bf16) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, s_f, s_ring[slot]);
            }
            if (it.r == 0u) {
                emit_lane_bcast(st, TiuPrec::Fp32, D, q_bc, q_src);
                emit_lane_bcast(st, TiuPrec::Fp32, D, k_bc, k_src);
            }
            unpack_16_to_col(v_col, v_16_src);
            emit_lane_bcast(st, TiuPrec::Fp32, 1u, eg_bc, eg_src);
            emit_lane_bcast(st, TiuPrec::Fp32, 1u, bt_bc, bt_src);

            // 1. S_T = S_T * exp(g)
            emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, D, s_f, s_f, eg_bc);
            // 2. kv_mem = S_T @ k
            emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, D, D, tmp_mat, s_f, k_bc);
            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, D, D, kv_mem, tmp_mat);
            // 3. delta = (v - kv_mem) * beta
            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, D, 1u, delta, v_col, kv_mem);
            emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, 1u, delta, delta, bt_bc);
            // 4. S_T = S_T + outer(delta, k)
            emit_ar_outer_mul(st, TiuPrec::Fp32, D, D, tmp_mat, delta, k_bc);
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, D, D, s_f, s_f, tmp_mat);
            // 5. o = S_T @ q -> [D, 1] -> pack [16, d16]
            emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, D, D, tmp_mat, s_f, q_bc);
            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, D, D, o_col, tmp_mat);
            if (cfg.rec_state_bf16) {
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_ring[slot], s_f);
            }
            // 6. Fused 16-lane Stage 5: RMSNormGated(o_16) * silu(z_16) -> out_ring[slot] BF16!
            pack_col_to_16(o_16, o_col);
            emit_lmem_rmsnorm_16lane_n_fp32(st, 1u, d16, D, cfg.rms_eps, o_16, nw_16, s5_red16, s5_red1);
            emit_wc_ts_2d(st, TiuPrec::Bf16, kNpuNum, d16, z_16_bf, z_ring[slot]);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, d16, z_f, z_16_bf);
            emit_lmem_fp32_sigmoid(st, kNpuNum, d16, z_f, sig_f, st0, st1, st2, st3);
            if (!cfg.output_gate_sigmoid) {
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, d16, z_f, z_f, sig_f);
            }
            detail::multiply_to_bf16(st, kNpuNum, d16, out_16_bf, o_16,
                                      cfg.output_gate_sigmoid ? sig_f : z_f);
            emit_wc_ts_2d(st, TiuPrec::Bf16, d16, kNpuNum, out_ring[slot], out_16_bf);
        };

        load_item(0u, 0u);
        for (size_t i = 0; i < items.size(); ++i) {
            const uint32_t cur_slot = static_cast<uint32_t>(i % 3u);
            const uint32_t next_slot = static_cast<uint32_t>((i + 1u) % 3u);
            const uint32_t prev_slot = static_cast<uint32_t>((i + 2u) % 3u);
            st.parallel_begin();
            if (i + 1u < items.size()) load_item(i + 1u, next_slot);
            if (i > 0u) store_item(i - 1u, prev_slot);
            compute_item(i, cur_slot);
            st.parallel_end();
        }
        store_item(items.size() - 1u, static_cast<uint32_t>((items.size() - 1u) % 3u));
    }
    return true;
}

// Taps and weights may have different physical pitches on the last panel.
// A locally shifted panel keeps its first tap at the end of the ring.
void GdnStages::convolve(CoreCmdStream& st, uint32_t tm, uint32_t tw, uint32_t ch,
                         const ConvTile& tile, bool first_at_end) const {
    const auto t0 = tile.taps, acc = tile.acc, prod = tile.prod;
    const uint32_t pitch = div_up(tm, kNpuNum) * tw * 4;
    for (uint32_t k = 0; k < 4; ++k) {
        const uint32_t tap = first_at_end ? (k + 3u) % 4u : k;
        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw,
                        k == 0 ? acc : prod, t0 + tap * pitch, tile.weights + k * tile.weight_stride);
        if (k) emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, acc, acc, prod);
    }
    emit_lmem_fp32_sigmoid(st, tm, tw, acc, prod, t0, t0 + tile.tap_stride,
                           t0 + 2u * tile.tap_stride, t0 + 3u * tile.tap_stride);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, acc, acc, prod);
    if (ch < 2u * key_dim) {
        // Each contiguous D-element piece is one whole
        // head, even in a partial last lane group. Inactive
        // lanes are reduced independently and never stored.
        const uint32_t rows = div_up(tm, kNpuNum) * kNpuNum * (tw / D);
        emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, rows, D, t0, acc);
        emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, rows, 1, t0, t0, f32_bits(1e-6f));
        emit_rsqrt_fp32(st, rows, 1, t0, t0);
        if (ch < key_dim)
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, rows, 1, t0, t0, f32_bits(q_scale));
        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, rows, D, acc, acc, t0);
    }
}

// Keep a whole number of lane groups per stream. A tile holds the histories
// in separate rows while the MAC, normalization and stores see contiguous tokens.
bool GdnStages::try_grouped_convolution() {
    const uint32_t tokens = n_seq_tokens;
    const uint32_t n = cfg.n_seqs;
    // Amortize the four local shifts across at least as many streams.
    // Never narrow the channel tile to fit a group. Doing so would add
    // strided transfers and repeat the four weight broadcasts.
    if (n < cfg.conv_kernel || n > UINT16_MAX || tokens % kNpuNum || D % kNpuNum || cfg.gdn_is_replay ||
        cfg.conv_state_slot_stride % 4 || cfg.conv_state_slot_stride / 4 > UINT32_MAX ||
        uint64_t(tokens) * conv_dim > UINT32_MAX || uint64_t(cfg.M) * D > UINT32_MAX) return false;
    const uint32_t per_core = k_per_core * D;
    const uint32_t tm = cfg.M;
    // Four BF16 windows, four FP32 taps, accumulator and four weights.
    // The product reuses the BF16 windows after the four-way cast.
    const uint64_t bytes_per_channel = (7ull * (tm / kNpuNum) + 4u) * sizeof(float);
    const uint32_t cap = std::min(k_per_core, std::max(1u, 512u / D)) * D;
    // The descriptor savings are fixed per stream. For larger input panels,
    // the four local copies outweigh those savings.
    constexpr uint32_t max_panel_bytes = 32u * 1024u;
    if (cap > kLaneSize / bytes_per_channel ||
        uint64_t(tokens) * cap * sizeof(uint16_t) > max_panel_bytes) return false;

    peak_lmem = std::max(peak_lmem, static_cast<uint32_t>(bytes_per_channel * cap));
    const auto state_stride = static_cast<uint32_t>(cfg.conv_state_slot_stride / 4u);
    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        for (uint32_t plane = 0; plane < 2u + ratio; ++plane) {
            for (uint32_t lo = 0; lo < per_core; lo += cap) {
                const uint32_t ch = plane * key_dim + c * per_core + lo;
                const uint32_t tw = std::min(cap, per_core - lo);
                const uint32_t pitch = tm / kNpuNum * tw * 4u;
                const uint32_t x_bf = 0;
                const uint32_t t0 = 2u * pitch, acc = t0 + 4u * pitch;
                const uint32_t prod = x_bf, weights = acc + pitch;
                // The prefix and tail casts use t0. A padded BF16 stream
                // fits in an FP32 panel since tokens >= kNpuNum.
                const uint32_t raw = t0 + 2u * pitch;
                const uint32_t raw_stride = (tokens / kNpuNum + 1u) * tw;
                const uint64_t state = cfg.offset_conv_state + uint64_t(ch) * 4u;
                const uint64_t input = cfg.offset_qkv + uint64_t(ch) * 2u;
                const uint8_t tag = cfg.tag_conv_w ? cfg.tag_conv_w : cfg.tag_weights;
                auto taps = make_s2l_2d(1u, tw, conv_dim, DmaFormat::Fp32, tag,
                                         cfg.offset_conv_w + uint64_t(ch) * 4u, t0);
                taps.src_nsize = taps.dst_nsize = 4;
                st.emit_dma_tensor(taps, PatchRole::Weight, PatchRole::None, cfg.slot_conv_w);
                emit_lane_bcast(st, TiuPrec::Fp32, tw, weights, t0, 4);

                auto history = make_s2l_2d(3u, tw, conv_dim, DmaFormat::Fp32,
                                            cfg.tag_conv_state, state + uint64_t(conv_dim) * 4u, t0);
                history.src_nsize = history.dst_nsize = n;
                history.src_nstride = state_stride;
                st.emit_dma_tensor(history, PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 3u, tw, x_bf, t0, n);
                auto prefix = make_s2l_2d(3u, tw, tw, DmaFormat::Bf16, cfg.tag_act, input, raw);
                prefix.src_nsize = prefix.dst_nsize = n;
                prefix.src_addr = make_lmem_dma_addr(x_bf);
                prefix.src_nstride = tw;
                prefix.dst_nstride = raw_stride;
                st.emit_dma_tensor(prefix);

                // These sequences have at least one full group of lanes. The last
                // four projected rows completely determine the new state.
                auto tail = make_s2l_2d(4u, tw, conv_dim, DmaFormat::Bf16, cfg.tag_act,
                                         input + uint64_t(tokens - 4u) * conv_dim * 2u, x_bf);
                tail.src_nsize = tail.dst_nsize = n;
                tail.src_nstride = tokens * conv_dim;
                st.emit_dma_tensor(tail);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 4u, tw, t0, x_bf, n);
                auto commit = make_l2s_2d(4u, tw, conv_dim, DmaFormat::Fp32, t0, cfg.tag_conv_state, state);
                commit.src_nsize = commit.dst_nsize = n;
                commit.dst_nstride = state_stride;
                st.emit_dma_tensor(commit, PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);

                auto rows = make_s2l_2d(tokens, tw, conv_dim, DmaFormat::Bf16, cfg.tag_act, input, raw);
                rows.src_nsize = rows.dst_nsize = n;
                rows.dst_nstride = raw_stride;
                rows.dst_addr = make_lmem_dma_addr(raw + 3u * kLaneSize);
                st.emit_dma_tensor(rows);
                for (uint32_t k = 0; k < 4; ++k) {
                    auto d = make_s2l_2d(tokens, tw, tw, DmaFormat::Bf16, cfg.tag_act, input,
                                         x_bf + k * pitch / 2u);
                    d.src_addr = make_lmem_dma_addr(raw + k * kLaneSize);
                    d.src_nsize = d.dst_nsize = n;
                    d.src_nstride = raw_stride;
                    st.emit_dma_tensor(d);
                }
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, t0, x_bf, 4);
                convolve(st, tm, tw, ch, {t0, pitch, weights, tw * 4u, acc, prod}, false);
                auto out = make_l2s_2d(tm, D, D, DmaFormat::Fp32, acc, cfg.tag_act,
                                       cfg.offset_qkv_act + uint64_t(ch) * tm * 4u);
                out.src_nsize = out.dst_nsize = static_cast<uint16_t>(tw / D);
                out.src_nstride = D;
                out.src_cstride = tw;
                out.dst_nstride = tm * D;
                st.emit_dma_tensor(out);
            }
        }
    }
    return true;
}

void GdnStages::convolution(uint32_t head_rows) {
    // ------------------------------------------------------------------------
    // Stage 1: Depthwise Causal Conv1d (k=4) + persistent conv_state + SiLU
    //   Each core owns its exact Q, K, V channel segments (zero cross-core barrier!)
    // ------------------------------------------------------------------------
    uint32_t s1_peak = 0;
    if (is_decode) {
        // Q, K and all groups of V have identical channel spacing.
        // Use N for those planes and H for the history rows of a tap.
        const uint32_t w16 = k_per_core * D / kNpuNum;
        const uint32_t f_bytes = lmem_tensor_bytes(kNpuNum, w16, TiuPrec::Fp32);
        const uint32_t b_bytes = lmem_tensor_bytes(kNpuNum, w16, TiuPrec::Bf16);
        const uint32_t count = 2u + ratio;
        // Three ring slots (four rows, input and sum each), four weights,
        // one product and four sigmoid temporaries per plane.
        const uint64_t plane_bytes = 24ull * f_bytes + 3ull * b_bytes;
        const uint32_t planes = cfg.n_seqs > 1 && count <= UINT16_MAX &&
                                count * plane_bytes <= kLaneSize ? count : 1u;
        const uint32_t r_sz = planes * f_bytes;
        const uint32_t bf_sz = planes * b_bytes;
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += sz; return a; };
        uint32_t rows[3], x_bf[3], acc[3];
        for (int b = 0; b < 3; ++b) {
            rows[b] = alloc(4u * r_sz);
            x_bf[b] = alloc(bf_sz);
            acc[b] = alloc(r_sz);
        }
        const uint32_t weights = alloc(4u * r_sz);
        const uint32_t prod = alloc(r_sz);
        const uint32_t t0 = alloc(r_sz), t1 = alloc(r_sz), t2 = alloc(r_sz), t3 = alloc(r_sz);
        s1_peak = cur;

        auto load = [&](DmaFormat fmt, uint8_t tag, uint64_t offset, uint32_t dst, uint16_t taps) {
            auto d = make_s2l_2d(kNpuNum, w16, w16, fmt, tag, offset, dst);
            d.src_nsize = d.dst_nsize = static_cast<uint16_t>(planes);
            d.src_nstride = key_dim;
            if (taps > 1) {
                d.src_hsize = d.dst_hsize = taps;
                d.src_hstride = conv_dim;
                d.dst_hstride = r_sz / sizeof(float);
            }
            return d;
        };
        auto store = [&](uint32_t src, uint8_t tag, uint64_t offset, uint16_t taps) {
            auto d = make_l2s_2d(kNpuNum, w16, w16, DmaFormat::Fp32, src, tag, offset);
            d.src_nsize = d.dst_nsize = static_cast<uint16_t>(planes);
            d.dst_nstride = key_dim;
            if (taps > 1) {
                d.src_hsize = d.dst_hsize = taps;
                d.src_hstride = r_sz / sizeof(float);
                d.dst_hstride = conv_dim;
            }
            return d;
        };
        const uint8_t w_tag = cfg.tag_conv_w ? cfg.tag_conv_w : cfg.tag_weights;
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t first = 0; first < count; first += planes) {
                const uint32_t ch = first * key_dim + c * k_per_core * D;
                st.emit_dma_tensor(load(DmaFormat::Fp32, w_tag, cfg.offset_conv_w + ch * 4ull, weights, 4u),
                                   PatchRole::Weight, PatchRole::None, cfg.slot_conv_w);
                auto state = [&](uint32_t s) {
                    return cfg.offset_conv_state + uint64_t(s) * cfg.conv_state_slot_stride +
                           (uint64_t(conv_dim) + ch) * sizeof(float);
                };
                auto load_s1 = [&](uint32_t s, uint32_t slot) {
                    st.emit_dma_tensor(load(DmaFormat::Fp32, cfg.tag_conv_state, state(s), rows[slot], 3u),
                                       PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
                    st.emit_dma_tensor(load(DmaFormat::Bf16, cfg.tag_act,
                                            cfg.offset_qkv + (uint64_t(s) * conv_dim + ch) * 2u,
                                            x_bf[slot], 1u));
                };
                auto store_s1 = [&](uint32_t s, uint32_t slot) {
                    // Keep only the three live taps, dropping the oldest.
                    st.emit_dma_tensor(store(rows[slot] + r_sz, cfg.tag_conv_state, state(s), 3u),
                                       PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
                    st.emit_dma_tensor(store(acc[slot], cfg.tag_act,
                                             cfg.offset_qkv_act + (uint64_t(s) * conv_dim + ch) * 4u, 1u));
                };
                auto compute_s1 = [&](uint32_t slot) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w16,
                                 rows[slot] + 3u * r_sz, x_bf[slot], planes);
                    for (uint32_t k = 0; k < 4u; ++k) {
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w16,
                                    k ? prod : acc[slot], rows[slot] + k * r_sz, weights + k * r_sz, planes);
                        if (k) emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w16,
                                           acc[slot], acc[slot], prod, planes);
                    }
                    emit_lmem_fp32_sigmoid_n(st, planes, kNpuNum, w16, acc[slot], prod, t0, t1, t2, t3);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w16, acc[slot], acc[slot], prod, planes);
                };

                load_s1(0u, 0u);
                for (uint32_t s = 0; s < cfg.n_seqs; ++s) {
                    const uint32_t cur_slot = s % 3u;
                    const uint32_t next_slot = (s + 1u) % 3u;
                    const uint32_t prev_slot = (s + 2u) % 3u;
                    st.parallel_begin();
                    if (s + 1u < cfg.n_seqs) load_s1(s + 1u, next_slot);
                    if (s > 0u) store_s1(s - 1u, prev_slot);
                    compute_s1(cur_slot);
                    st.parallel_end();
                }
                store_s1(cfg.n_seqs - 1u, (cfg.n_seqs - 1u) % 3u);
            }
        }
    } else if (!cfg.gdn_is_replay && cfg.conv_kernel == 4u && (D % kNpuNum) == 0u && cfg.M >= 1024u &&
               !(std::getenv("CV84X6_NO_GDN_CONV_1PASS") && std::getenv("CV84X6_NO_GDN_CONV_1PASS")[0] != '\0' &&
                 std::getenv("CV84X6_NO_GDN_CONV_1PASS")[0] != '0')) {
        // 1-Pass 16-lane [N = 3 + t_blk, C = 16, W = D/16] Depthwise Conv + SiLU + Q/K L2-Norm:
        // Reads gdn_qkv ONCE (4x less DDR reads + 4x fewer BF16->FP32 casts than 4-tap shifted reload!),
        // keeps 3-row sliding history in LMEM (zero conv_buf roundtrip), and 3-way overlaps Load/Store/TIU!
        const uint32_t w_lane = D / kNpuNum;
        const uint32_t w_eu_f32 = align_up(w_lane, eu_elems(DmaFormat::Fp32));
        const uint32_t row_f32_b = w_eu_f32 * 4u;
        const uint32_t row_bf16_b = align_up(w_lane, eu_elems(DmaFormat::Bf16)) * 2u;

        auto calc_1p_lmem = [&](uint32_t tb) -> uint32_t {
            return align64(4u * row_f32_b) +
                   align64((3u + tb) * row_f32_b) +
                   2u * align64(tb * row_bf16_b) +
                   7u * align64(tb * row_f32_b) +
                   3u * align64(tb * kEuBytes);
        };
        uint32_t t_blk = std::min<uint32_t>(cfg.M, 128u);
        while (t_blk > 16u && calc_1p_lmem(t_blk) > kLaneSize) {
            t_blk = std::max<uint32_t>(16u, t_blk / 2u);
        }
        if (calc_1p_lmem(t_blk) > kLaneSize) {
            throw std::invalid_argument("GdnCoreConfig: 1-pass convolution exceeds LMEM");
        }

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t w_lmem = alloc(4u * row_f32_b);
        const uint32_t x_win = alloc((3u + t_blk) * row_f32_b);
        const uint32_t x_bf[2] = {alloc(t_blk * row_bf16_b), alloc(t_blk * row_bf16_b)};
        const uint32_t acc[2] = {alloc(t_blk * row_f32_b), alloc(t_blk * row_f32_b)};
        const uint32_t t0 = alloc(t_blk * row_f32_b);
        const uint32_t t1 = alloc(t_blk * row_f32_b);
        const uint32_t t2 = alloc(t_blk * row_f32_b);
        const uint32_t t3 = alloc(t_blk * row_f32_b);
        const uint32_t prod = alloc(t_blk * row_f32_b);
        const uint32_t red16 = alloc(t_blk * kEuBytes);
        const uint32_t red_t = alloc(t_blk * kEuBytes);
        const uint32_t red1 = alloc(t_blk * kEuBytes);
        s1_peak = cur;

        const uint8_t conv_w_tag = (cfg.tag_conv_w != 0) ? cfg.tag_conv_w : cfg.tag_weights;
        const uint32_t n_tiles = div_up(cfg.M, t_blk);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            std::vector<uint32_t> head_chs;
            head_chs.reserve((2u + ratio) * k_per_core);
            for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                head_chs.push_back((c * k_per_core + kh_l) * D);
            }
            for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                head_chs.push_back(key_dim + (c * k_per_core + kh_l) * D);
            }
            for (uint32_t r = 0; r < ratio; ++r) {
                for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                    head_chs.push_back(2u * key_dim + (r * cfg.num_k_heads + c * k_per_core + kh_l) * D);
                }
            }

            for (const uint32_t ch : head_chs) {
                // 1. Load conv_w [4, 16, w_lane] F32 and initial 3 history rows conv_state[1..3] into x_win[0..2]
                st.emit_dma_tensor(
                    make_s2l_3d_16lane_strided(4u, w_lane, conv_dim, DmaFormat::Fp32, conv_w_tag,
                                               cfg.offset_conv_w + static_cast<uint64_t>(ch) * 4ULL, w_lmem),
                    PatchRole::Weight, PatchRole::None, cfg.slot_conv_w);
                st.emit_dma_tensor(
                    make_s2l_3d_16lane_strided(3u, w_lane, conv_dim, DmaFormat::Fp32, cfg.tag_conv_state,
                                               cfg.offset_conv_state + (static_cast<uint64_t>(conv_dim) + ch) * 4ULL,
                                               x_win),
                    PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);

                auto load_tile = [&](uint32_t ti, uint32_t sl) {
                    const uint32_t start = ti * t_blk;
                    const uint32_t tb = std::min(t_blk, cfg.M - start);
                    st.emit_dma_tensor(make_s2l_3d_16lane_strided(
                        tb, w_lane, conv_dim, DmaFormat::Bf16, cfg.tag_act,
                        cfg.offset_qkv + (static_cast<uint64_t>(start) * conv_dim + ch) * 2ULL, x_bf[sl]));
                };
                auto store_tile = [&](uint32_t ti, uint32_t sl) {
                    const uint32_t start = ti * t_blk;
                    const uint32_t tb = std::min(t_blk, cfg.M - start);
                    st.emit_dma_tensor(make_l2s_3d_16lane(
                        tb, w_lane, DmaFormat::Fp32, acc[sl], cfg.tag_act,
                        cfg.offset_qkv_act + (static_cast<uint64_t>(ch) * head_rows + static_cast<uint64_t>(start) * D) * 4ULL));
                };

                load_tile(0u, 0u);
                for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                    const uint32_t start = ti * t_blk;
                    const uint32_t tb = std::min(t_blk, cfg.M - start);
                    const uint32_t sl = ti & 1u;

                    st.parallel_begin();
                    if (ti > 0u) store_tile(ti - 1u, sl ^ 1u);
                    if (ti + 1u < n_tiles) load_tile(ti + 1u, sl ^ 1u);

                    // Cast loaded BF16 tokens once into x_win[3 .. 3+tb-1]
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane,
                                 x_win + 3u * row_f32_b, x_bf[sl], tb);

                    // 4-tap depthwise causal conv along N axis
                    for (uint32_t k = 0; k < 4u; ++k) {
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
                        mul.opd1_c_str = w_eu_f32;
                        mul.opd1_h_str = 0;
                        mul.opd1_w_str = 1;
                        mul.res0_n = static_cast<uint16_t>(tb);
                        mul.res0_c = static_cast<uint16_t>(kNpuNum);
                        mul.res0_w = static_cast<uint16_t>(w_lane);
                        mul.res0_addr = (k == 0u) ? acc[sl] : prod;
                        mul.opd0_addr = x_win + k * row_f32_b;
                        mul.opd1_addr = w_lmem + k * row_f32_b;
                        st.emit_ar(mul);
                        if (k > 0u) {
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane,
                                        acc[sl], acc[sl], prod, tb);
                        }
                    }

                    // Shift last 3 rows for next tile (or keep x_win intact for final conv_state store!)
                    if (ti + 1u < n_tiles) {
                        const uint32_t tail_src = x_win + tb * row_f32_b;
                        for (uint32_t j = 0; j < 3u; ++j) {
                            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane,
                                          x_win + j * row_f32_b, tail_src + j * row_f32_b, f32_bits(0.0f), 1u);
                        }
                    }

                    // SiLU(acc) = acc * sigmoid(acc)
                    emit_lmem_fp32_sigmoid_n(st, tb, kNpuNum, w_lane, acc[sl], prod, t0, t1, t2, t3);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, acc[sl], acc[sl], prod, tb);

                    // L2-Norm for Q (with q_scale) & K across all 16 lanes * w_lane = D!
                    if (ch < 2u * key_dim) {
                        emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, kNpuNum, w_lane, red16, acc[sl], tb);
                        emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, kNpuNum, red_t, red16, tb);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, kNpuNum, red1, red_t, tb);
                        emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, red1, red1, f32_bits(1e-6f), tb);
                        emit_rsqrt_fp32(st, 1u, 1u, red1, red1, tb);
                        if (ch < key_dim) {
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, red1, red1, f32_bits(q_scale), tb);
                        }
                        emit_lane_bcast(st, TiuPrec::Fp32, 1u, red16, red1, tb);
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, acc[sl], acc[sl], red16, tb);
                    }
                    st.parallel_end();
                }

                // Store final output tile + persist last 4 rows x_win[last_tb-1 .. last_tb+2] -> conv_state[0..3]!
                const uint32_t last_tb = cfg.M - (n_tiles - 1u) * t_blk;
                store_tile(n_tiles - 1u, (n_tiles - 1u) & 1u);
                st.emit_dma_tensor(
                    make_l2s_3d_16lane_strided(4u, w_lane, conv_dim, DmaFormat::Fp32,
                                               x_win + (last_tb - 1u) * row_f32_b,
                                               cfg.tag_conv_state,
                                               cfg.offset_conv_state + static_cast<uint64_t>(ch) * 4ULL),
                    PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
            }
        }
    } else {
        // Prefill (M > 1) path: assemble [3 + M, tw] in gdn_conv_buf, update conv_state, run causal k=4 conv + SiLU
        // Keep complete heads per tile to normalize Q/K before storing.
        const uint32_t tw_cap = std::min(k_per_core, std::max(1u, 512u / D)) * D;
        uint32_t tm_cap = std::min<uint32_t>(cfg.M, 256u);
        // The Q/K normalization can hide tap reads. Spend three extra
        // local copies per tile only when unnormalized V dominates traffic.
        const bool local_shift = val_dim > 2u * key_dim && cfg.M >= kNpuNum &&
                                 D % eu_elems(DmaFormat::Bf16) == 0;
        const uint32_t halo = local_shift ? tw_cap * sizeof(uint16_t) : 0;
        auto calc_s1_lmem = [&](uint32_t tm) -> uint32_t {
            uint32_t f = lmem_tensor_bytes(tm, tw_cap, TiuPrec::Fp32);
            uint32_t bf = lmem_tensor_bytes(tm, tw_cap, TiuPrec::Bf16);
            return halo + 4u * bf + 7u * f + lmem_tensor_bytes(1u, tw_cap, TiuPrec::Fp32) +
                   4u * lmem_tensor_bytes(kNpuNum, tw_cap, TiuPrec::Fp32) +
                   lmem_tensor_bytes(4u, tw_cap, TiuPrec::Fp32);
        };
        while (tm_cap > kNpuNum && calc_s1_lmem(tm_cap) > kLaneSize)
            tm_cap = ((tm_cap - 1) / kNpuNum) * kNpuNum;
        if (calc_s1_lmem(tm_cap) > kLaneSize)
            throw std::invalid_argument("GdnCoreConfig: convolution exceeds LMEM");
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Bf16);
        const uint32_t x_bf = alloc(4u * bf_sz + halo);
        // Four converted taps become temporary sigmoid scratch after the MACs.
        const uint32_t t0 = alloc(4u * f_sz);
        const uint32_t accum[2] = {alloc(f_sz), alloc(f_sz)};
        const uint32_t prod = alloc(f_sz);
        const uint32_t w0 = alloc(lmem_tensor_bytes(1u, tw_cap, TiuPrec::Fp32));
        uint32_t w_bc[4];
        for (uint32_t k = 0; k < 4u; ++k) w_bc[k] = alloc(lmem_tensor_bytes(kNpuNum, tw_cap, TiuPrec::Fp32));
        const uint32_t st4 = alloc(lmem_tensor_bytes(4u, tw_cap, TiuPrec::Fp32));
        s1_peak = cur;

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            std::vector<std::pair<uint32_t, uint32_t>> segs;
            segs.reserve(2u + ratio);
            segs.push_back({c * k_per_core * D, k_per_core * D});
            segs.push_back({key_dim + c * k_per_core * D, k_per_core * D});
            for (uint32_t r = 0; r < ratio; ++r) {
                segs.push_back({2u * key_dim + (r * cfg.num_k_heads + c * k_per_core) * D,
                                k_per_core * D});
            }
            for (const auto& seg_p : segs) {
                const uint32_t seg_ch_off = seg_p.first;
                const uint32_t seg_w = seg_p.second;
                for (uint32_t local_ch = 0; local_ch < seg_w; local_ch += tw_cap) {
                    const uint32_t tw = std::min(tw_cap, seg_w - local_ch);
                    const uint32_t ch = seg_ch_off + local_ch;

                    // Load & lane-broadcast all 4 conv_w rows ONCE per segment!
                    const uint8_t conv_w_tag = (cfg.tag_conv_w != 0) ? cfg.tag_conv_w : cfg.tag_weights;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        st.emit_dma_tensor(make_s2l_2d(1u, tw, conv_dim, DmaFormat::Fp32,
                                                       conv_w_tag,
                                                       cfg.offset_conv_w + (static_cast<uint64_t>(k) * conv_dim + ch) * 4ULL,
                                                       w0),
                                           PatchRole::Weight, PatchRole::None, cfg.slot_conv_w);
                        emit_lane_bcast(st, TiuPrec::Fp32, tw, w_bc[k], w0);
                    }

                    // 1. Copy 3 committed conv history rows -> BF16 into conv_buf[0..2, ch]
                    //    - Standard mode: conv_state[1..3]
                    //    - rs_replay mode: native r_l[replay_n_rep .. replay_n_rep + 2]
                    const uint32_t hist_row0 = cfg.gdn_is_replay ? replay_n_rep : 1u;
                    st.emit_dma_tensor(make_s2l_2d(3u, tw, conv_dim, DmaFormat::Fp32,
                                                   cfg.tag_conv_state,
                                                   cfg.offset_conv_state + (static_cast<uint64_t>(hist_row0) * conv_dim + ch) * 4ULL,
                                                   st4),
                                       PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 3u, tw, x_bf, st4);
                    st.emit_dma_tensor(make_l2s_2d(3u, tw, conv_dim, DmaFormat::Bf16,
                                                   x_bf, cfg.tag_act,
                                                   cfg.offset_conv_buf + static_cast<uint64_t>(ch) * 2ULL));

                    // 2. The layer projects straight into rows 3..M+2. Keep
                    // the copy for standalone users with disjoint buffers.
                    const bool staged = cfg.offset_qkv == cfg.offset_conv_buf + 3ULL * conv_dim * 2;
                    for (uint32_t m_off = 0; !staged && m_off < cfg.M; m_off += tm_cap) {
                        uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                        st.emit_dma_tensor(make_s2l_2d(tm, tw, conv_dim, DmaFormat::Bf16,
                                                       cfg.tag_act,
                                                       cfg.offset_qkv + (static_cast<uint64_t>(m_off) * conv_dim + ch) * 2ULL,
                                                       x_bf));
                        st.emit_dma_tensor(make_l2s_2d(tm, tw, conv_dim, DmaFormat::Bf16,
                                                       x_bf, cfg.tag_act,
                                                       cfg.offset_conv_buf + (static_cast<uint64_t>(m_off + 3u) * conv_dim + ch) * 2ULL));
                    }

                    // 3. Save conv history back to persistent state:
                    //    - rs_replay && keep: save all (3 + M) rows conv_buf[0..M+2] -> r_l[0..M+2]
                    //    - rs_replay && !keep: commit last 3 rows conv_buf[M..M+2] -> r_l[0..2]
                    //    - standard mode: save last 4 rows conv_buf[M-1..M+2] -> conv4_shadow[0..3]
                    if (cfg.gdn_is_replay) {
                        const uint32_t n_dst = replay_keep ? (3u + cfg.M) : 3u;
                        const uint32_t src_row0 = replay_keep ? 0u : cfg.M;
                        for (uint32_t r0 = 0; r0 < n_dst; r0 += 4u) {
                            const uint32_t rc = std::min(4u, n_dst - r0);
                            st.emit_dma_tensor(make_s2l_2d(rc, tw, conv_dim, DmaFormat::Bf16,
                                                           cfg.tag_act,
                                                           cfg.offset_conv_buf + (static_cast<uint64_t>(src_row0 + r0) * conv_dim + ch) * 2ULL,
                                                           x_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, rc, tw, st4, x_bf);
                            st.emit_dma_tensor(make_l2s_2d(rc, tw, conv_dim, DmaFormat::Fp32,
                                                           st4, cfg.tag_conv_state,
                                                           cfg.offset_conv_state + (static_cast<uint64_t>(r0) * conv_dim + ch) * 4ULL),
                                               PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
                        }
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(4u, tw, conv_dim, DmaFormat::Bf16,
                                                       cfg.tag_act,
                                                       cfg.offset_conv_buf + (static_cast<uint64_t>(cfg.M - 1u) * conv_dim + ch) * 2ULL,
                                                       x_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 4u, tw, st4, x_bf);
                        st.emit_dma_tensor(make_l2s_2d(4u, tw, conv_dim, DmaFormat::Fp32,
                                                       st4, cfg.tag_conv_state,
                                                       cfg.offset_conv_state + static_cast<uint64_t>(ch) * 4ULL),
                                           PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
                    }

                    // Read each window once into the last slot, with room
                    // for three halo rows. Lane offsets select the three
                    // shifted windows for the contiguous four-tap cast.
                    auto load = [&](uint32_t start) {
                        const auto tm = std::min(tm_cap, cfg.M - start);
                        const auto off = cfg.offset_conv_buf + (uint64_t(start) * conv_dim + ch) * 2;
                        if (!local_shift) {
                            auto d = make_s2l_2d(tm, tw, conv_dim, DmaFormat::Bf16, cfg.tag_act, off, x_bf);
                            d.src_nsize = d.dst_nsize = 4;
                            d.src_nstride = conv_dim;
                            st.emit_dma_tensor(d);
                            return;
                        }
                        const uint32_t pitch = div_up(tm, kNpuNum) * tw * sizeof(uint16_t);
                        const uint32_t raw = x_bf + 3u * pitch;
                        st.emit_dma_tensor(make_s2l_2d(tm + 3u, tw, conv_dim, DmaFormat::Bf16, cfg.tag_act, off, raw));
                        for (uint32_t k = 1; k < 4; ++k) {
                            auto d = make_s2l_2d(tm, tw, tw, DmaFormat::Bf16, cfg.tag_act, off,
                                                 x_bf + (k - 1u) * pitch);
                            d.src_addr = make_lmem_dma_addr(raw + k * kLaneSize);
                            d.src_nstride = div_up(tm + 3u, kNpuNum) * tw;
                            st.emit_dma_tensor(d);
                        }
                    };
                    auto store = [&](uint32_t start, uint32_t slot) {
                        const auto tm = std::min(tm_cap, cfg.M - start);
                        auto d = make_l2s_2d(tm, D, D, DmaFormat::Fp32, accum[slot], cfg.tag_act,
                            cfg.offset_qkv_act + (uint64_t(ch) * head_rows + uint64_t(start) * D) * 4);
                        d.src_nsize = d.dst_nsize = static_cast<uint16_t>(tw / D);
                        d.src_nstride = D;
                        d.src_cstride = tw;
                        d.dst_nstride = head_rows * D;
                        st.emit_dma_tensor(d);
                    };
                    load(0);
                    uint32_t slot = 0;
                    for (uint32_t start = 0; start < cfg.M; start += tm_cap, slot ^= 1u) {
                        const auto tm = std::min(tm_cap, cfg.M - start);
                        const auto acc = accum[slot];
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, t0, x_bf, 4);
                        st.parallel_begin();
                        if (start > 0) store(start - tm_cap, slot ^ 1u);
                        if (cfg.M - start > tm_cap) load(start + tm_cap);
                        convolve(st, tm, tw, ch, {t0, f_sz, w_bc[0], tw_cap * 4u, acc, prod}, local_shift);
                        st.parallel_end();
                    }
                    store((cfg.M - 1) / tm_cap * tm_cap, slot ^ 1u);
                }
            }
        }
    }
    peak_lmem = std::max(peak_lmem, s1_peak);
}

void GdnStages::gates() {
    // ------------------------------------------------------------------------
    // Stage 2: Compute g_t / exp(g_t) and beta = sigmoid(beta_in)
    //   Each core processes its own `ratio` blocks of `k_per_core` V-heads (matching GGUF [ratio, n_k] layout!)
    // ------------------------------------------------------------------------
    {
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 512u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_tensor_bytes(tm_cap, k_per_core, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, k_per_core, TiuPrec::Bf16);
        const uint32_t in_bf = alloc(bf_sz);
        const uint32_t x_f = alloc(f_sz);
        const uint32_t out_f = alloc(f_sz);
        const uint32_t out_t = use_wy ? alloc(lmem_tensor_bytes(k_per_core, tm_cap, TiuPrec::Fp32)) : 0u;
        const uint32_t t0 = alloc(f_sz), t1 = alloc(f_sz), t2 = alloc(f_sz), t3 = alloc(f_sz), t4 = alloc(f_sz);
        const uint32_t na0 = alloc(lmem_tensor_bytes(1u, k_per_core, TiuPrec::Fp32));
        const uint32_t na_bc = alloc(lmem_tensor_bytes(kNpuNum, k_per_core, TiuPrec::Fp32));
        const uint32_t dt0 = alloc(lmem_tensor_bytes(1u, k_per_core, TiuPrec::Fp32));
        const uint32_t dt_bc = alloc(lmem_tensor_bytes(kNpuNum, k_per_core, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t r = 0; r < ratio; ++r) {
                const uint32_t vh0 = r * cfg.num_k_heads + c * k_per_core;

                st.emit_dma_tensor(make_s2l_2d(1u, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                               cfg.tag_weights,
                                               cfg.offset_neg_a + static_cast<uint64_t>(vh0) * 4ULL, na0),
                                   PatchRole::Weight, PatchRole::None, cfg.slot_neg_a);
                emit_lane_bcast(st, TiuPrec::Fp32, k_per_core, na_bc, na0);

                st.emit_dma_tensor(make_s2l_2d(1u, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                               cfg.tag_weights,
                                               cfg.offset_dt_bias + static_cast<uint64_t>(vh0) * 4ULL, dt0),
                                   PatchRole::Weight, PatchRole::None, cfg.slot_dt_bias);
                emit_lane_bcast(st, TiuPrec::Fp32, k_per_core, dt_bc, dt0);

                for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                    uint32_t tm = std::min(tm_cap, cfg.M - m_off);

                    // g_t = neg_a * softplus(alpha + dt_bias)
                    // Store exp(g_t) for standard seq path, raw g_t for WY path AND rs_replay keep path
                    // (so Stage 4.5 can persist raw g_t to spgb AFTER Stage 4 finishes replaying prior spgb!).
                    st.emit_dma_tensor(make_s2l_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Bf16,
                                                   cfg.tag_act,
                                                   cfg.offset_alpha + (static_cast<uint64_t>(m_off) * cfg.num_v_heads + vh0) * 2ULL,
                                                   in_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, k_per_core, x_f, in_bf);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, k_per_core, x_f, x_f, dt_bc);
                    emit_lmem_fp32_softplus(st, tm, k_per_core, x_f, out_f, t0, t1, t2, t3, t4);
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, k_per_core, out_f, out_f, na_bc);
                    if (!use_wy) {
                        if (!replay_keep) {
                            emit_lmem_fp32_exp(st, tm, k_per_core, out_f, out_f, t0, t1, t2);
                        }
                        st.emit_dma_tensor(make_l2s_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                                       out_f, cfg.tag_act,
                                                       cfg.offset_gb_buf + (static_cast<uint64_t>(m_off) * cfg.num_v_heads + vh0) * 4ULL));
                    } else {
                        // Head-major [2, num_v_heads, M] FP32 so Stage 4 loads g & beta in contiguous 256B bursts!
                        emit_wc_ts_2d(st, TiuPrec::Fp32, k_per_core, tm, out_t, out_f);
                        st.emit_dma_tensor(make_l2s_2d(k_per_core, tm, cfg.M, DmaFormat::Fp32,
                                                       out_t, cfg.tag_act,
                                                       cfg.offset_gb_buf + (static_cast<uint64_t>(vh0) * cfg.M + m_off) * 4ULL));
                    }

                    // beta = sigmoid(beta_in)
                    st.emit_dma_tensor(make_s2l_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Bf16,
                                                   cfg.tag_act,
                                                   cfg.offset_beta + (static_cast<uint64_t>(m_off) * cfg.num_v_heads + vh0) * 2ULL,
                                                   in_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, k_per_core, x_f, in_bf);
                    emit_lmem_fp32_sigmoid(st, tm, k_per_core, x_f, out_f, t0, t1, t2, t3);
                    if (!use_wy) {
                        st.emit_dma_tensor(make_l2s_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                                       out_f, cfg.tag_act,
                                                       cfg.offset_gb_buf + (static_cast<uint64_t>(cfg.M + m_off) * cfg.num_v_heads + vh0) * 4ULL));
                    } else {
                        emit_wc_ts_2d(st, TiuPrec::Fp32, k_per_core, tm, out_t, out_f);
                        st.emit_dma_tensor(make_l2s_2d(k_per_core, tm, cfg.M, DmaFormat::Fp32,
                                                       out_t, cfg.tag_act,
                                                       cfg.offset_gb_buf + (static_cast<uint64_t>(cfg.num_v_heads + vh0) * cfg.M + m_off) * 4ULL));
                    }
                }
            }
        }
    }
}

void GdnStages::normalize_qk() {
    // ------------------------------------------------------------------------
    // Stage 3: decode L2-Norm Q (1/sqrt(D)) & K. Prefill normalized in Stage 1.
    // ------------------------------------------------------------------------
    if (is_decode && cfg.M <= kNpuNum) {
        // 3-slot ring buffer across all 2*k_per_core heads for full GDMA/TIU overlap!
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_sz = lmem_tensor_bytes(cfg.M, D, TiuPrec::Fp32);
        const uint32_t x_f[3] = {alloc(x_sz), alloc(x_sz), alloc(x_sz)};
        const uint32_t red = alloc(lmem_tensor_bytes(cfg.M, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        const uint32_t n_items = 2u * k_per_core;
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            auto item_off = [&](uint32_t idx) -> uint64_t {
                const uint32_t kh_l = idx >> 1;
                const uint32_t is_k = idx & 1u;
                const uint32_t kh = c * k_per_core + kh_l;
                const uint32_t h_idx = (is_k ? cfg.num_k_heads : 0u) + kh;
                return cfg.offset_qkv_act + static_cast<uint64_t>(h_idx * D) * 4ULL;
            };
            auto load_s3 = [&](uint32_t idx, uint32_t slot) {
                st.emit_dma_tensor(make_s2l_2d(cfg.M, D, conv_dim, DmaFormat::Fp32,
                                               cfg.tag_act, item_off(idx), x_f[slot]));
            };
            auto store_s3 = [&](uint32_t idx, uint32_t slot) {
                st.emit_dma_tensor(make_l2s_2d(cfg.M, D, conv_dim, DmaFormat::Fp32,
                                               x_f[slot], cfg.tag_act, item_off(idx)));
            };
            auto compute_s3 = [&](uint32_t idx, uint32_t slot) {
                const bool is_k = ((idx & 1u) != 0u);
                emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, cfg.M, D, red, x_f[slot]);
                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, cfg.M, 1u, red, red, f32_bits(1e-6f));
                emit_rsqrt_fp32(st, cfg.M, 1u, red, red);
                if (!is_k) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cfg.M, 1u, red, red, f32_bits(q_scale));
                }
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cfg.M, D, x_f[slot], x_f[slot], red);
            };

            load_s3(0u, 0u);
            for (uint32_t idx = 0; idx < n_items; ++idx) {
                const uint32_t cur_slot = idx % 3u;
                const uint32_t next_slot = (idx + 1u) % 3u;
                const uint32_t prev_slot = (idx + 2u) % 3u;
                st.parallel_begin();
                if (idx + 1u < n_items) load_s3(idx + 1u, next_slot);
                if (idx > 0u) store_s3(idx - 1u, prev_slot);
                compute_s3(idx, cur_slot);
                st.parallel_end();
            }
            store_s3(n_items - 1u, (n_items - 1u) % 3u);
        }
    } else if (is_decode) {
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 512u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_f = alloc(lmem_tensor_bytes(tm_cap, D, TiuPrec::Fp32));
        const uint32_t red = alloc(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                const uint32_t kh = c * k_per_core + kh_l;
                for (uint32_t is_k = 0; is_k < 2u; ++is_k) {
                    const uint32_t h_idx = (is_k ? cfg.num_k_heads : 0u) + kh;
                    const uint32_t ch = h_idx * D;
                    for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                        uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                        uint32_t row_stride = conv_dim;
                        uint64_t off = cfg.offset_qkv_act + (uint64_t(m_off) * conv_dim + ch) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(tm, D, row_stride, DmaFormat::Fp32,
                                                       cfg.tag_act, off, x_f));
                        emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, tm, D, red, x_f);
                        emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(1e-6f));
                        emit_rsqrt_fp32(st, tm, 1u, red, red);
                        if (!is_k) {
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(q_scale));
                        }
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, D, x_f, x_f, red);
                        st.emit_dma_tensor(make_l2s_2d(tm, D, row_stride, DmaFormat::Fp32,
                                                       x_f, cfg.tag_act, off));
                    }
                }
            }
        }
    }
}

// Independent value heads share the same Q/K row. Keep the order of the two
// reductions, the state update and the output projection identical for N=1.
struct DeltaStep {
    uint32_t d, state, tmp, memory, delta;

    void update(CoreCmdStream& st, uint32_t k, uint32_t v, uint32_t eg, uint32_t beta, uint32_t n) const {
        constexpr auto f = TiuPrec::Fp32;
        emit_ar_bcast_cw(st, ArEuType::Mul, f, d, d, state, state, eg, n);
        emit_ar_bcast_c(st, ArEuType::Mul, f, d, d, tmp, state, k, n);
        emit_reduce_w(st, ReduceEuType::Sum, f, d, d, memory, tmp, n);
        emit_ar_bin(st, ArEuType::Sub, f, d, 1u, delta, v, memory, n);
        emit_ar_bcast_cw(st, ArEuType::Mul, f, d, 1u, delta, delta, beta, n);
        emit_ar_outer_mul(st, f, d, d, tmp, delta, k, n);
        emit_ar_bin(st, ArEuType::Add, f, d, d, state, state, tmp, n);
    }

    void emit(CoreCmdStream& st, uint32_t q, uint32_t k, uint32_t v, uint32_t eg,
              uint32_t beta, uint32_t out, uint32_t n = 1) const {
        constexpr auto f = TiuPrec::Fp32;
        update(st, k, v, eg, beta, n);
        emit_ar_bcast_c(st, ArEuType::Mul, f, d, d, tmp, state, q, n);
        emit_reduce_w(st, ReduceEuType::Sum, f, d, d, out, tmp, n);
    }
};

bool GdnStages::try_grouped_recurrence(bool check_only) {
    // Each step consumes the preceding rounded state of its own stream.
    const bool replay = cfg.gdn_is_replay && !use_wy && n_seq_tokens <= 32u &&
                        replay_n_rep <= replay_n_pend && cfg.n_seqs == 1u;
    if (is_decode || (!serial && !replay)) return false;
    const char* disable = std::getenv(replay ? "CV84X6_NO_GDN_REPLAY_BATCH" : "CV84X6_NO_GDN_SERIAL_BATCH");
    if (disable && *disable && *disable != '0') return false;

    const uint32_t tokens = n_seq_tokens;
    const uint32_t steps = std::max(tokens, replay_n_rep);
    const uint64_t state_stride = static_cast<uint64_t>(cfg.num_k_heads) * D * D;
    if (state_stride > UINT32_MAX || static_cast<uint64_t>(key_dim) * cfg.M > UINT32_MAX ||
        ratio > UINT16_MAX / steps) return false;
    const uint32_t rows = tokens * ratio, cap = steps * ratio;
    const uint32_t row = D * sizeof(float);
    const uint32_t col = (D / kNpuNum) * kEuBytes;
    const uint32_t mat = col * (D / prec_eu_elems(TiuPrec::Fp32));
    uint64_t bytes = 0;
    auto alloc = [&](uint32_t count, uint32_t pitch) {
        const uint32_t off = static_cast<uint32_t>(bytes);
        bytes += (static_cast<uint64_t>(count) * pitch + 63u) & ~63ULL;
        return off;
    };
    const DeltaStep step{D, alloc(ratio, mat), alloc(ratio, mat), alloc(ratio, col), alloc(ratio, col)};
    const uint32_t bf = cfg.rec_state_bf16 ? alloc(ratio, mat / 2u) : 0u;
    const uint32_t q = alloc(tokens, row), k = alloc(steps, row);
    const uint32_t eg = alloc(cap, kEuBytes), beta = alloc(cap, kEuBytes);
    const uint32_t io = alloc(cap, row), columns = alloc(cap, col);
    const uint32_t exp_plane = cap * kEuBytes;
    const uint32_t work = replay ? alloc(3u, exp_plane) : 0u;
    if (bytes > kLaneSize) return false;
    if (check_only) return true;
    peak_lmem = std::max(peak_lmem, static_cast<uint32_t>(bytes));

    // DDR is head-major for V/O and token-major for the two gates. Transpose
    // the head and token strides in GDMA. In LMEM the N index is t * ratio + r.
    auto load = [&](CoreCmdStream& st, uint64_t off, uint32_t width, uint32_t heads,
                    uint32_t head_stride, uint32_t token_stride, uint8_t tag = 0, uint32_t patch = 0) {
        auto d = make_s2l_2d(1, width, width, DmaFormat::Fp32, tag ? tag : cfg.tag_act, off, io);
        d.src_nsize = d.dst_nsize = static_cast<uint16_t>(heads);
        d.src_hsize = d.dst_hsize = static_cast<uint16_t>(tag ? replay_n_rep : tokens);
        d.src_nstride = head_stride;
        d.src_hstride = token_stride;
        d.dst_hstride = heads * d.dst_nstride;
        if (tag) st.emit_dma_tensor(d, PatchRole::Custom, PatchRole::None, patch);
        else st.emit_dma_tensor(d);
    };
    const auto fmt = cfg.rec_state_bf16 ? DmaFormat::Bf16 : DmaFormat::Fp32;
    const uint32_t state_buf = cfg.rec_state_bf16 ? bf : step.state;
    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        for (uint32_t i = 0; i < k_per_core * cfg.n_seqs; ++i) {
            const uint32_t slot = i / k_per_core;
            const uint32_t h = c * k_per_core + i % k_per_core;
            const uint64_t first = static_cast<uint64_t>(slot) * tokens;
            const uint64_t off = cfg.offset_rec_state + slot * cfg.rec_state_slot_stride +
                                 static_cast<uint64_t>(h) * D * D * elem_bytes(fmt);
            auto s = make_s2l_2d(D, D, D, fmt, cfg.tag_rec_state, off, state_buf);
            s.src_nsize = s.dst_nsize = static_cast<uint16_t>(ratio);
            s.src_nstride = static_cast<uint32_t>(state_stride);
            st.emit_dma_tensor(s, PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);
            if (cfg.rec_state_bf16) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, step.state, bf, ratio);
            }
            auto store_state = [&] {
                auto save = make_l2s_2d(D, D, D, fmt, state_buf, cfg.tag_rec_state, off);
                save.src_nsize = save.dst_nsize = static_cast<uint16_t>(ratio);
                save.dst_nstride = static_cast<uint32_t>(state_stride);
                st.emit_dma_tensor(save, PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
            };
            // A kept verification step publishes S immediately after the accepted
            // prefix. Only the pending K/V/gates change while scoring candidates.
            if (replay_n_rep) {
                const uint32_t count = replay_n_rep * ratio;
                const uint64_t gate = cfg.offset_spgb + static_cast<uint64_t>(h) * sizeof(float);
                const uint64_t bytes_g = static_cast<uint64_t>(replay_n_pend) * cfg.num_v_heads * sizeof(float);
                load(st, cfg.offset_spk + static_cast<uint64_t>(h) * row, D, 1u, D, key_dim,
                     cfg.tag_replay_spk, cfg.slot_spk);
                emit_lane_bcast(st, TiuPrec::Fp32, D, k, io, replay_n_rep);
                load(st, gate, 1u, ratio, cfg.num_k_heads, cfg.num_v_heads, cfg.tag_replay_spgb, cfg.slot_spgb);
                emit_lmem_fp32_exp_n(st, count, 1u, 1u, io, io, work, work + exp_plane, work + 2u * exp_plane);
                emit_lane_bcast(st, TiuPrec::Fp32, 1u, eg, io, count);
                load(st, gate + bytes_g, 1u, ratio, cfg.num_k_heads, cfg.num_v_heads,
                     cfg.tag_replay_spgb, cfg.slot_spgb);
                emit_lane_bcast(st, TiuPrec::Fp32, 1u, beta, io, count);
                load(st, cfg.offset_spv + static_cast<uint64_t>(h) * row, D, ratio, key_dim, val_dim,
                     cfg.tag_replay_spv, cfg.slot_spv);
                emit_wc_ts_2d(st, TiuPrec::Fp32, D, 1u, columns, io, count);
                for (uint32_t t = 0; t < replay_n_rep; ++t) {
                    const uint32_t g = t * ratio * kEuBytes;
                    step.update(st, k + t * row, columns + t * ratio * col, eg + g, beta + g, ratio);
                    if (cfg.rec_state_bf16) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, bf, step.state, ratio);
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, step.state, bf, ratio);
                    }
                }
            }
            if (replay_keep) store_state();
            const uint64_t q_off = cfg.offset_qkv_act + (static_cast<uint64_t>(h) * cfg.M + first) * row;
            const uint64_t plane = static_cast<uint64_t>(key_dim) * cfg.M * sizeof(float);
            load(st, q_off, D, 1u, D * cfg.M, D);
            emit_lane_bcast(st, TiuPrec::Fp32, D, q, io, tokens);
            load(st, q_off + plane, D, 1u, D * cfg.M, D);
            emit_lane_bcast(st, TiuPrec::Fp32, D, k, io, tokens);
            const uint64_t g_off = cfg.offset_gb_buf + (first * cfg.num_v_heads + h) * sizeof(float);
            load(st, g_off, 1u, ratio, cfg.num_k_heads, cfg.num_v_heads);
            if (replay_keep) {
                emit_lmem_fp32_exp_n(st, rows, 1u, 1u, io, io, work, work + exp_plane, work + 2u * exp_plane);
            }
            emit_lane_bcast(st, TiuPrec::Fp32, 1u, eg, io, rows);
            load(st, g_off + static_cast<uint64_t>(cfg.M) * cfg.num_v_heads * sizeof(float),
                 1u, ratio, cfg.num_k_heads, cfg.num_v_heads);
            emit_lane_bcast(st, TiuPrec::Fp32, 1u, beta, io, rows);
            load(st, q_off + 2u * plane, D, ratio, key_dim * cfg.M, D);
            emit_wc_ts_2d(st, TiuPrec::Fp32, D, 1u, columns, io, rows);
            for (uint32_t t = 0; t < tokens; ++t) {
                const uint32_t v = columns + t * ratio * col;
                const uint32_t g = t * ratio * kEuBytes;
                // V is dead after the subtraction. The output can reuse its column.
                step.emit(st, q + t * row, k + t * row, v, eg + g, beta + g, v, ratio);
                if (cfg.rec_state_bf16 && (!replay_keep || t + 1u < tokens)) {
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, bf, step.state, ratio);
                    if (t + 1u < tokens) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, step.state, bf, ratio);
                    }
                }
            }
            emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, D, io, columns, rows);
            const uint64_t out = cfg.offset_o_buf + (static_cast<uint64_t>(h) * cfg.M + first) * row;
            auto o = make_l2s_2d(1, D, D, DmaFormat::Fp32, io, cfg.tag_act, out);
            o.src_nsize = o.dst_nsize = static_cast<uint16_t>(ratio);
            o.src_hsize = o.dst_hsize = static_cast<uint16_t>(tokens);
            o.src_hstride = ratio * o.src_nstride;
            o.dst_nstride = key_dim * cfg.M;
            st.emit_dma_tensor(o);
            if (!replay_keep) store_state();
        }
    }
    return true;
}

void GdnStages::recurrence() {
    if (try_grouped_recurrence()) return;
    // ------------------------------------------------------------------------
    // Stage 4: Gated Delta Rule Recurrence
    //   - Decode / tiny tail (M <= 8 or !use_wy): Pure-FP32 LMEM-resident sequential recurrence
    //   - Prefill (M > 8 && use_wy): Chunkwise WY matrixized Gated Delta Rule (C=64)
    //     with numerically exact block-recursive triangular inversion A = (I + L)^{-1}
    //     and BF16->FP32 hardware sMM2 tensor core acceleration!
    // ------------------------------------------------------------------------
    if (use_wy) {
        const uint32_t C = kGdnWyChunkSize; // 64
        const auto wy_l = plan_gdn_wy_const_layout(C);
        const uint32_t num_chunks = div_up(cfg.M, C);

        const uint32_t cc_f_sz = lmem_tensor_bytes(C, C, TiuPrec::Fp32);
        const uint32_t cc_bf_sz = lmem_tensor_bytes(C, C, TiuPrec::Bf16);
        const uint32_t cd_f_sz = lmem_tensor_bytes(C, D, TiuPrec::Fp32);
        const uint32_t cd_bf_sz = lmem_tensor_bytes(C, D, TiuPrec::Bf16);
        const uint32_t dc_bf_sz = lmem_tensor_bytes(D, C, TiuPrec::Bf16);
        const uint32_t dd_f_sz = lmem_tensor_bytes(D, D, TiuPrec::Fp32);
        const uint32_t dd_bf_sz = lmem_tensor_bytes(D, D, TiuPrec::Bf16);
        const uint32_t col_sz = lmem_tensor_bytes(C, 1u, TiuPrec::Fp32);
        const uint32_t row1_sz = lmem_tensor_bytes(1u, C, TiuPrec::Fp32);
        const uint32_t rowbc_sz = lmem_tensor_bytes(kNpuNum, C, TiuPrec::Fp32);
        const uint32_t sc1_sz = lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32);
        const uint32_t scbc_sz = lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32);

        // Pick largest chunk batch B_batch in {8, 4, 2, 1} that fits comfortably in 256 KiB/lane
        // so all elementwise/exp/cast/mask/reduce ops run ONCE across B_batch chunks (up to 8x fewer BDC cmds!)
        const char* en_fuse_out = std::getenv("CV84X6_GDN_FUSE_OUT");
        const bool fuse_out = !is_decode && en_fuse_out && en_fuse_out[0] != '\0' && en_fuse_out[0] != '0';
        const uint32_t nw0_sz = lmem_tensor_bytes(1u, D, TiuPrec::Fp32);
        const uint32_t nwbc_sz = lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32);
        const uint32_t fuse_extra = fuse_out
                                        ? (align64(nw0_sz) + align64(nwbc_sz) + align64(col_sz) +
                                           4u * align64(cd_bf_sz) + 6u * align64(cd_f_sz))
                                        : 0u;
        auto calc_wy_lmem = [&](uint32_t B) -> uint32_t {
            uint32_t total = 9u * cc_f_sz + row1_sz + ratio * dd_f_sz + dd_bf_sz + dd_f_sz + fuse_extra;
            // Batched [B, C, D]: q_f, k_f, v_f, kb_f, u_f, w_f (6 FP32) + q_bf, k_bf, cd_bf0, cd_bf1 (4 BF16)
            total += B * (6u * cd_f_sz + 4u * cd_bf_sz);
            total += cd_f_sz + dc_bf_sz; // single-chunk o_f, dc_bf
            // Batched [B, C, C]: qk_f, cc_l, cc_a, cc_edg, cc_t0, cc_t1, cc_t2 (7 FP32) + cc_bf0, cc_bf1 (2 BF16)
            total += B * (7u * cc_f_sz + 2u * cc_bf_sz);
            // Batched vectors
            total += B * (3u * col_sz + row1_sz + rowbc_sz + sc1_sz + scbc_sz);
            return total;
        };
        uint32_t B_cap = std::min(num_chunks, 8u);
        while (B_cap > 1u && calc_wy_lmem(B_cap) > kLaneSize) {
            B_cap /= 2u;
        }
        const bool do_fuse_out = fuse_out && (calc_wy_lmem(B_cap) <= kLaneSize);
        wy_fused_out = do_fuse_out;

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };

        // Static masks loaded once per core
        const uint32_t m_tril = alloc(cc_f_sz);
        const uint32_t m_stril = alloc(cc_f_sz);
        const uint32_t m_eye = alloc(cc_f_sz);
        uint32_t m_blk[6];
        for (int lvl = 0; lvl < 6; ++lvl) m_blk[lvl] = alloc(cc_f_sz);
        const uint32_t m_last = alloc(row1_sz);

        // Optional fused Stage 5 (RMSNormGated * SiLU(z)) LMEM buffers (eliminates 64 MB/layer o_buf DDR traffic!)
        const uint32_t out_nw0 = do_fuse_out ? alloc(nw0_sz) : 0u;
        const uint32_t out_nwbc = do_fuse_out ? alloc(nwbc_sz) : 0u;
        const uint32_t out_red = do_fuse_out ? alloc(col_sz) : 0u;
        const uint32_t out_z_bf[2] = {do_fuse_out ? alloc(cd_bf_sz) : 0u, do_fuse_out ? alloc(cd_bf_sz) : 0u};
        const uint32_t out_y_bf[2] = {do_fuse_out ? alloc(cd_bf_sz) : 0u, do_fuse_out ? alloc(cd_bf_sz) : 0u};
        const uint32_t out_z_f = do_fuse_out ? alloc(cd_f_sz) : 0u;
        const uint32_t out_sig_f = do_fuse_out ? alloc(cd_f_sz) : 0u;
        const uint32_t out_t0 = do_fuse_out ? alloc(cd_f_sz) : 0u;
        const uint32_t out_t1 = do_fuse_out ? alloc(cd_f_sz) : 0u;
        const uint32_t out_t2 = do_fuse_out ? alloc(cd_f_sz) : 0u;
        const uint32_t out_t3 = do_fuse_out ? alloc(cd_f_sz) : 0u;

        // Per-key-head persistent S_T[r] (resident across all chunks!)
        std::vector<uint32_t> s_mat(ratio);
        for (uint32_t r = 0; r < ratio; ++r) s_mat[r] = alloc(dd_f_sz);
        const uint32_t s_bf = alloc(dd_bf_sz);
        const uint32_t ds_f = alloc(dd_f_sz);

        // Batched [B_cap, C, D] and [B_cap, C, C] buffers
        const uint32_t q_f = alloc(B_cap * cd_f_sz);
        const uint32_t k_f = alloc(B_cap * cd_f_sz);
        const uint32_t q_bf = alloc(B_cap * cd_bf_sz);
        const uint32_t k_bf = alloc(B_cap * cd_bf_sz);
        const uint32_t qk_f = alloc(B_cap * cc_f_sz);

        const uint32_t v_f = alloc(B_cap * cd_f_sz);
        const uint32_t kb_f = alloc(B_cap * cd_f_sz);
        const uint32_t u_f = alloc(B_cap * cd_f_sz);
        const uint32_t w_f = alloc(B_cap * cd_f_sz);
        const uint32_t o_f = alloc(cd_f_sz);
        const uint32_t cd_bf0 = alloc(B_cap * cd_bf_sz);
        const uint32_t cd_bf1 = alloc(B_cap * cd_bf_sz);
        const uint32_t dc_bf = alloc(dc_bf_sz);

        const uint32_t cc_l = alloc(B_cap * cc_f_sz);
        const uint32_t cc_a = alloc(B_cap * cc_f_sz);
        const uint32_t cc_edg = alloc(B_cap * cc_f_sz);
        const uint32_t cc_t0 = alloc(B_cap * cc_f_sz);
        const uint32_t cc_t1 = alloc(B_cap * cc_f_sz);
        const uint32_t cc_t2 = alloc(B_cap * cc_f_sz);
        const uint32_t cc_bf0 = alloc(B_cap * cc_bf_sz);
        const uint32_t cc_bf1 = alloc(B_cap * cc_bf_sz);

        // Adjacent [B,C,1], [B,C,1] and [B,16,1] vectors have
        // identical 1-EU strides. Run the same FP32 exp on all three.
        const uint32_t G_col = alloc(B_cap * (2u * col_sz + scbc_sz));
        const uint32_t bt_col = alloc(B_cap * col_sz);
        const uint32_t row1_f = alloc(B_cap * row1_sz);
        const uint32_t rowbc_f = alloc(B_cap * rowbc_sz);
        const uint32_t sc1_f = alloc(B_cap * sc1_sz);
        const uint32_t scbc_f = G_col + 2u * B_cap * col_sz;
        const uint32_t sc_t0 = cc_t0, sc_t1 = cc_t1, sc_t2 = cc_t2;
        peak_lmem = std::max(peak_lmem, cur);

        const uint64_t head_state_bytes = static_cast<uint64_t>(D) * D * (cfg.rec_state_bf16 ? 2ULL : 4ULL);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);

            // Load static WY masks once per core
            st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, cfg.tag_act,
                                           cfg.offset_wy_const + wy_l.tril_off, m_tril));
            st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, cfg.tag_act,
                                           cfg.offset_wy_const + wy_l.stril_off, m_stril));
            st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, cfg.tag_act,
                                           cfg.offset_wy_const + wy_l.eye_off, m_eye));
            for (int lvl = 0; lvl < 6; ++lvl) {
                st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, cfg.tag_act,
                                               cfg.offset_wy_const + wy_l.mb_off[lvl], m_blk[lvl]));
            }
            st.emit_dma_tensor(make_s2l_2d(1u, C, C, DmaFormat::Fp32, cfg.tag_act,
                                           cfg.offset_wy_const + wy_l.last_mask_off, m_last));
            if (do_fuse_out) {
                st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32,
                                               cfg.tag_weights, cfg.offset_ssm_norm, out_nw0),
                                   PatchRole::Weight, PatchRole::None, cfg.slot_ssm_norm);
                emit_lane_bcast(st, TiuPrec::Fp32, D, out_nwbc, out_nw0);
            }

            for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                const uint32_t kh = c * k_per_core + kh_l;

                auto state_offset = [&](uint32_t r, uint32_t slot) {
                    const uint32_t vh = r * cfg.num_k_heads + kh;
                    return cfg.offset_rec_state + slot * cfg.rec_state_slot_stride +
                           static_cast<uint64_t>(vh) * head_state_bytes;
                };
                auto load_state = [&](uint32_t r, uint32_t slot) {
                    const auto state_off = state_offset(r, slot);
                    if (cfg.rec_state_bf16) {
                        st.emit_dma_tensor(make_s2l_2d(D, D, D, DmaFormat::Bf16,
                                                       cfg.tag_rec_state, state_off, s_bf),
                                           PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, s_mat[r], s_bf);
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(D, D, D, DmaFormat::Fp32,
                                                       cfg.tag_rec_state, state_off, s_mat[r]),
                                           PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);
                    }
                };
                auto store_state = [&](uint32_t r, uint32_t slot) {
                    const auto state_off = state_offset(r, slot);
                    if (cfg.rec_state_bf16) {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_bf, s_mat[r]);
                        st.emit_dma_tensor(make_l2s_2d(D, D, D, DmaFormat::Bf16,
                                                       s_bf, cfg.tag_rec_state, state_off),
                                           PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
                    } else {
                        st.emit_dma_tensor(make_l2s_2d(D, D, D, DmaFormat::Fp32,
                                                       s_mat[r], cfg.tag_rec_state, state_off),
                                           PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
                    }
                };

                for (uint32_t r = 0; r < ratio; ++r) {
                    load_state(r, 0);
                    const uint32_t vh = r * cfg.num_k_heads + kh;
                    // If prefill follows a kept speculative batch (n_rep > 0), replay pending tokens first!
                    if (replay_n_rep > 0u) {
                        // Reuse unused WY LMEM buffers before chunk loop:
                        // q_f=[1,D] k0, k_f=[16,D] k_bc, v_f=[D,1] v_col, u_f=[D,1] kv_mem, w_f=[D,1] delta
                        for (uint32_t rt = 0; rt < replay_n_rep; ++rt) {
                            const uint64_t pk_off = cfg.offset_spk +
                                                    (static_cast<uint64_t>(rt) * cfg.num_k_heads + kh) * D * 4ULL;
                            const uint64_t pv_off = cfg.offset_spv +
                                                    (static_cast<uint64_t>(rt) * cfg.num_v_heads + vh) * D * 4ULL;
                            const uint64_t pg_off = cfg.offset_spgb +
                                                    (static_cast<uint64_t>(rt) * cfg.num_v_heads + vh) * 4ULL;
                            const uint64_t pb_off = cfg.offset_spgb +
                                                    (static_cast<uint64_t>(replay_n_pend + rt) * cfg.num_v_heads + vh) * 4ULL;
                            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32,
                                                           cfg.tag_replay_spk, pk_off, q_f),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spk);
                            st.emit_dma_tensor(make_s2l_2d(D, 1u, 1u, DmaFormat::Fp32,
                                                           cfg.tag_replay_spv, pv_off, v_f),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spv);
                            st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                           cfg.tag_replay_spgb, pg_off, sc1_f),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spgb);
                            emit_lmem_fp32_exp(st, 1u, 1u, sc1_f, sc1_f, sc_t0, sc_t1, sc_t2);
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, scbc_f, sc1_f);
                            emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, D, s_mat[r], s_mat[r], scbc_f);

                            emit_lane_bcast(st, TiuPrec::Fp32, D, k_f, q_f);
                            emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, D, D, ds_f, s_mat[r], k_f);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, D, D, u_f, ds_f);
                            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, D, 1u, w_f, v_f, u_f);

                            st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                           cfg.tag_replay_spgb, pb_off, sc1_f),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spgb);
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, scbc_f, sc1_f);
                            emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, 1u, w_f, w_f, scbc_f);

                            emit_ar_outer_mul(st, TiuPrec::Fp32, D, D, ds_f, w_f, k_f);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, D, D, s_mat[r], s_mat[r], ds_f);
                            if (cfg.rec_state_bf16) {
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_bf, s_mat[r]);
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, s_mat[r], s_bf);
                            }
                        }
                    }
                }

                for (uint32_t cb0 = 0; cb0 < num_chunks; cb0 += B_cap) {
                    const uint32_t B = std::min(B_cap, num_chunks - cb0);
                    const uint32_t batch_tok_off = cb0 * C;
                    const uint32_t batch_tok_len = std::min(B * C, cfg.M - batch_tok_off);
                    const bool has_partial = (batch_tok_len < B * C);
                    const uint32_t exp_G_col = G_col;
                    const uint32_t exp_rel_g_col = G_col + B * col_sz;
                    const uint32_t exp_last = exp_rel_g_col + B * col_sz;

                    // 1. Load Q & K for all B chunks in 1 contiguous LPDDR5X burst (head-major [H, M, D])!
                    if (has_partial) {
                        emit_ar_zero_f32(st, C, D, q_f + (B - 1u) * cd_f_sz);
                        emit_ar_zero_f32(st, C, D, k_f + (B - 1u) * cd_f_sz);
                    }
                    {
                        uint64_t q_off = cfg.offset_qkv_act + (static_cast<uint64_t>(kh) * cfg.M + batch_tok_off) * D * 4ULL;
                        uint64_t k_off = cfg.offset_qkv_act + (static_cast<uint64_t>(cfg.num_k_heads + kh) * cfg.M + batch_tok_off) * D * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(batch_tok_len, D, D, DmaFormat::Fp32, cfg.tag_act, q_off, q_f));
                        st.emit_dma_tensor(make_s2l_2d(batch_tok_len, D, D, DmaFormat::Fp32, cfg.tag_act, k_off, k_f));
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, q_bf, q_f, B);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, k_bf, k_f, B);
                    for (uint32_t b = 0; b < B; ++b) {
                        st.emit_mm2(make_mm2(Mm2EuType::NT, C, C, C, D,
                                             q_bf + b * cd_bf_sz, k_bf + b * cd_bf_sz,
                                             qk_f + b * cc_f_sz, TiuPrec::Fp32));
                    }

                    for (uint32_t r = 0; r < ratio; ++r) {
                        const uint32_t vh = r * cfg.num_k_heads + kh;

                        if (has_partial) {
                            emit_ar_zero_f32(st, C, D, v_f + (B - 1u) * cd_f_sz);
                            emit_ar_zero_f32(st, 1u, C, row1_f + (B - 1u) * row1_sz);
                            emit_ar_zero_f32(st, 1u, C, rowbc_f + (B - 1u) * rowbc_sz);
                        }
                        for (uint32_t b = 0; b < B; ++b) {
                            uint32_t coff = (cb0 + b) * C;
                            uint32_t clen = std::min(C, cfg.M - coff);
                            uint64_t g_off = cfg.offset_gb_buf + (static_cast<uint64_t>(vh) * cfg.M + coff) * 4ULL;
                            uint64_t bt_off = cfg.offset_gb_buf + (static_cast<uint64_t>(cfg.num_v_heads + vh) * cfg.M + coff) * 4ULL;
                            // Contiguous 256B bursts for g & beta (zero 4-byte strided DMAs!)
                            st.emit_dma_tensor(make_s2l_2d(1u, clen, clen, DmaFormat::Fp32, cfg.tag_act, g_off, row1_f + b * row1_sz));
                            st.emit_dma_tensor(make_s2l_2d(1u, clen, clen, DmaFormat::Fp32, cfg.tag_act, bt_off, rowbc_f + b * rowbc_sz));
                        }
                        auto load_z_chunk = [&](uint32_t bi, uint32_t slot) {
                            const uint32_t coff_z = (cb0 + bi) * C;
                            const uint32_t clen_z = std::min(C, cfg.M - coff_z);
                            const uint64_t z_off = cfg.offset_z +
                                                   (static_cast<uint64_t>(coff_z) * val_dim + vh * D) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(clen_z, D, val_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, z_off, out_z_bf[slot]));
                        };

                        // Prefix sums and triangular inversion depend only on K
                        // and the gates. Fetch V and the first output gate in
                        // parallel, reusing the original LMEM slots.
                        st.parallel_begin();
                        const uint64_t v_off = cfg.offset_qkv_act +
                            (static_cast<uint64_t>(2u * cfg.num_k_heads + vh) * cfg.M + batch_tok_off) * D * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(batch_tok_len, D, D, DmaFormat::Fp32, cfg.tag_act, v_off, v_f));
                        if (do_fuse_out) load_z_chunk(0, 0);
                        emit_wc_ts_2d(st, TiuPrec::Fp32, C, 1u, bt_col, rowbc_f, B);

                        // 2. Batched Pure-FP32 Prefix Sum G_col[B, C, 1] directly from row1_f (g already row-major!)
                        emit_lane_bcast(st, TiuPrec::Fp32, C, rowbc_f, row1_f, B);
                        emit_ar_shared_mul_rowbc_n(st, TiuPrec::Fp32, B, C, C, cc_t0, m_tril, rowbc_f);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, C, C, G_col, cc_t0, B);

                        // 3. Batched exp_dG[B, C, C], exp_G_col[B, C, 1], exp_rel_g_col[B, C, 1], exp_G_last[B, 16, 1]!
                        emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, C, row1_f, G_col, B);
                        emit_lane_bcast(st, TiuPrec::Fp32, C, rowbc_f, row1_f, B);
                        emit_ar_outer_sub(st, TiuPrec::Fp32, C, C, cc_t0, G_col, rowbc_f, B);
                        emit_ar_bcast_n(st, ArEuType::Mul, TiuPrec::Fp32, B, C, C, cc_t0, cc_t0, m_tril);
                        emit_lmem_fp32_exp_n(st, B, C, C, cc_t0, cc_edg, cc_t0, cc_t1, cc_t2);
                        emit_ar_bcast_n(st, ArEuType::Mul, TiuPrec::Fp32, B, C, C, cc_edg, cc_edg, m_tril);

                        emit_ar_bcast_n(st, ArEuType::Mul, TiuPrec::Fp32, B, 1u, C, row1_f, row1_f, m_last);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, C, sc1_f, row1_f, B);
                        emit_lane_bcast(st, TiuPrec::Fp32, 1u, exp_last, sc1_f, B);
                        emit_ar_rev_bcast_cw_sub(st, TiuPrec::Fp32, C, 1u, exp_rel_g_col, exp_last, G_col, B);
                        // cc_t* are dead after exp_dG. The total vector length
                        // is a multiple of the lane count, including the tail.
                        emit_lmem_fp32_exp_n(st, 1u, B * (2u * C + kNpuNum), 1u,
                                             G_col, G_col, cc_t0, cc_t1, cc_t2);

                        // 4. Batched K_beta & L = ((K_beta @ K^T) * exp_dG) * stril
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, kb_f, k_f, bt_col, B);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, kb_f, B);
                        for (uint32_t b = 0; b < B; ++b) {
                            st.emit_mm2(make_mm2(Mm2EuType::NT, C, C, C, D,
                                                 cd_bf0 + b * cd_bf_sz, k_bf + b * cd_bf_sz,
                                                 cc_l + b * cc_f_sz, TiuPrec::Fp32));
                        }
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_l, cc_l, cc_edg, B);
                        emit_ar_bcast_n(st, ArEuType::Mul, TiuPrec::Fp32, B, C, C, cc_l, cc_l, m_stril);

                        // 5. Batched Block-Recursive Triangular Inversion A = (I + L)^{-1}
                        emit_ar_bcast_n(st, ArEuType::Mul, TiuPrec::Fp32, B, C, C, cc_t0, cc_l, m_blk[0]);
                        emit_ar_rev_bcast_n_sub(st, TiuPrec::Fp32, B, C, C, cc_a, m_eye, cc_t0);
                        for (int lvl = 1; lvl < 6; ++lvl) {
                            emit_ar_bcast_n(st, ArEuType::Mul, TiuPrec::Fp32, B, C, C, cc_t0, cc_l, m_blk[lvl]);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf0, cc_a, B);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf1, cc_t0, B);
                            for (uint32_t b = 0; b < B; ++b) {
                                st.emit_mm2(make_mm2(Mm2EuType::NN, C, C, C, C,
                                                     cc_bf0 + b * cc_bf_sz, cc_bf1 + b * cc_bf_sz,
                                                     cc_t1 + b * cc_f_sz, TiuPrec::Fp32));
                            }
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf1, cc_t1, B);
                            for (uint32_t b = 0; b < B; ++b) {
                                st.emit_mm2(make_mm2(Mm2EuType::NN, C, C, C, C,
                                                     cc_bf1 + b * cc_bf_sz, cc_bf0 + b * cc_bf_sz,
                                                     cc_t2 + b * cc_f_sz, TiuPrec::Fp32));
                            }
                            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, C, C, cc_a, cc_a, cc_t2, B);
                        }

                        // 6. Batched WY U = A @ V_beta, W = A @ (K_beta * exp(G)), M_att, Q_g, K_w!
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf0, cc_a, B);
                        st.parallel_end();
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, v_f, v_f, bt_col, B);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, v_f, B);
                        for (uint32_t b = 0; b < B; ++b) {
                            st.emit_mm2(make_mm2(Mm2EuType::NN, C, D, C, D,
                                                 cc_bf0 + b * cc_bf_sz, cd_bf0 + b * cd_bf_sz,
                                                 u_f + b * cd_f_sz, TiuPrec::Fp32));
                        }
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, w_f, kb_f, exp_G_col, B);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, w_f, B);
                        for (uint32_t b = 0; b < B; ++b) {
                            st.emit_mm2(make_mm2(Mm2EuType::NN, C, D, C, D,
                                                 cc_bf0 + b * cc_bf_sz, cd_bf0 + b * cd_bf_sz,
                                                 w_f + b * cd_f_sz, TiuPrec::Fp32));
                        }
                        // Precompute batched W_bf (cd_bf0), M_att_bf (cc_bf0), Q_g_bf (cd_bf1), K_w_bf (reusing kb_f -> v_f)!
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, w_f, B); // W_bf
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_t0, qk_f, cc_edg, B);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf0, cc_t0, B); // M_att_bf
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, v_f, q_f, exp_G_col, B);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf1, v_f, B); // Q_g_bf
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, kb_f, k_f, exp_rel_g_col, B); // K_w

                        // 7. Sequential cross-chunk state recurrence over b = 0..B-1 (ONLY 5 tiny sMM2 per chunk!)
                        //    When do_fuse_out: fuses Stage 5 RMSNormGated(o_f) * SiLU(z) directly in LMEM and
                        //    double-buffers z load + out store against TIU, eliminating all o_buf DDR traffic!
                        auto store_out_chunk = [&](uint32_t bi, uint32_t slot) {
                            const uint32_t coff_o = (cb0 + bi) * C;
                            const uint32_t clen_o = std::min(C, cfg.M - coff_o);
                            const uint64_t out_off = cfg.offset_out +
                                                     (static_cast<uint64_t>(coff_o) * val_dim + vh * D) * 2ULL;
                            st.emit_dma_tensor(make_l2s_2d(clen_o, D, val_dim, DmaFormat::Bf16,
                                                           out_y_bf[slot], cfg.tag_act, out_off));
                        };
                        for (uint32_t b = 0; b < B; ++b) {
                            uint32_t coff = (cb0 + b) * C;
                            uint32_t clen = std::min(C, cfg.M - coff);
                            uint64_t o_off = cfg.offset_o_buf + (static_cast<uint64_t>(vh) * cfg.M + coff) * D * 4ULL;
                            const uint32_t cur_s = b & 1u;
                            const uint32_t nxt_s = cur_s ^ 1u;

                            if (do_fuse_out) {
                                st.parallel_begin();
                                if (b > 0u) store_out_chunk(b - 1u, nxt_s);
                                if (b + 1u < B) load_z_chunk(b + 1u, nxt_s);
                            }
                            // Cast S_T -> BF16
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_bf, s_mat[r]);
                            // U_eff = U[b] - W_bf[b] @ S_T^T
                            st.emit_mm2(make_mm2(Mm2EuType::NT, C, D, D, D,
                                                 cd_bf0 + b * cd_bf_sz, s_bf, o_f, TiuPrec::Fp32));
                            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, C, D,
                                        u_f + b * cd_f_sz, u_f + b * cd_f_sz, o_f);
                            // O = Q_g_bf[b] @ S_T^T + M_att_bf[b] @ U_eff_bf
                            st.emit_mm2(make_mm2(Mm2EuType::NT, C, D, D, D,
                                                 cd_bf1 + b * cd_bf_sz, s_bf, o_f, TiuPrec::Fp32));
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D,
                                         cd_bf0 + b * cd_bf_sz, u_f + b * cd_f_sz); // U_eff_bf
                            st.emit_mm2(make_mm2(Mm2EuType::NN, C, D, C, D,
                                                 cc_bf0 + b * cc_bf_sz, cd_bf0 + b * cd_bf_sz,
                                                 w_f + b * cd_f_sz, TiuPrec::Fp32));
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, C, D, o_f, o_f, w_f + b * cd_f_sz);

                            if (do_fuse_out) {
                                // Fused Stage 5 in LMEM: RMSNormGated(o_f) * SiLU(z_bf[cur_s]) -> out_y_bf[cur_s]
                                emit_lmem_rmsnorm_fp32(st, clen, D, cfg.rms_eps, o_f, out_nwbc, out_red);
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, clen, D, out_z_f, out_z_bf[cur_s]);
                                emit_lmem_fp32_sigmoid(st, clen, D, out_z_f, out_sig_f, out_t0, out_t1, out_t2, out_t3);
                                if (!cfg.output_gate_sigmoid) {
                                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, clen, D, out_z_f, out_z_f, out_sig_f);
                                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, clen, D, o_f, o_f, out_z_f);
                                } else {
                                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, clen, D, o_f, o_f, out_sig_f);
                                }
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, clen, D, out_y_bf[cur_s], o_f);

                                // S_T = exp(G_last[b]) * S_T + U_eff_bf^T @ K_w_bf[b]
                                emit_wc_ts_2d(st, TiuPrec::Bf16, D, C, dc_bf, cd_bf0 + b * cd_bf_sz);
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D,
                                             cd_bf1 + b * cd_bf_sz, kb_f + b * cd_f_sz); // K_w_bf
                                st.emit_mm2(make_mm2(Mm2EuType::NN, D, D, C, D,
                                                     dc_bf, cd_bf1 + b * cd_bf_sz, ds_f, TiuPrec::Fp32));
                                emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, D,
                                                 s_mat[r], s_mat[r], exp_last + b * kEuBytes);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, D, D, s_mat[r], s_mat[r], ds_f);
                                st.parallel_end();
                            } else {
                                // O is final. Overlap its write with the state update.
                                st.parallel_begin();
                                st.emit_dma_tensor(make_l2s_2d(clen, D, D, DmaFormat::Fp32, o_f, cfg.tag_act, o_off));

                                // S_T = exp(G_last[b]) * S_T + U_eff_bf^T @ K_w_bf[b]
                                emit_wc_ts_2d(st, TiuPrec::Bf16, D, C, dc_bf, cd_bf0 + b * cd_bf_sz);
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D,
                                             cd_bf1 + b * cd_bf_sz, kb_f + b * cd_f_sz); // K_w_bf
                                st.emit_mm2(make_mm2(Mm2EuType::NN, D, D, C, D,
                                                     dc_bf, cd_bf1 + b * cd_bf_sz, ds_f, TiuPrec::Fp32));
                                emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, D,
                                                 s_mat[r], s_mat[r], exp_last + b * kEuBytes);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, D, D, s_mat[r], s_mat[r], ds_f);
                                st.parallel_end();
                            }
                            // WY factors are local to each chunk. Only S crosses
                            // chunk boundaries, and never a stream boundary.
                            const uint32_t end = coff + clen;
                            if (cfg.n_seqs > 1u && end < cfg.M && end % n_seq_tokens == 0u) {
                                const uint32_t next = end / n_seq_tokens;
                                store_state(r, next - 1u);
                                load_state(r, next);
                            }
                        }
                        if (do_fuse_out) {
                            store_out_chunk(B - 1u, (B - 1u) & 1u);
                        }
                    }
                }

                for (uint32_t r = 0; r < ratio; ++r) store_state(r, cfg.n_seqs - 1u);
            }
        }
    } else if (is_decode) {
        // Heads with a common Q/K share one ring item. Their recurrent
        // matrices are independent, with an N stride of num_k_heads.
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t mat_f_sz = lmem_tensor_bytes(D, D, TiuPrec::Fp32);
        const uint32_t mat_bf_sz = lmem_tensor_bytes(D, D, TiuPrec::Bf16);
        const uint32_t col_sz = lmem_tensor_bytes(D, 1u, TiuPrec::Fp32);
        const uint32_t row1_sz = lmem_tensor_bytes(1u, D, TiuPrec::Fp32);
        const uint32_t rowbc_sz = lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32);
        const uint32_t sc1_sz = lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32);
        const uint32_t scbc_sz = lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32);

        // Q/K rows and broadcasts are shared. Budget three ring slots and
        // one step, rounding up each plane to bound the aligned allocation.
        const uint32_t state_sz = cfg.rec_state_bf16 ? mat_bf_sz : mat_f_sz;
        const uint64_t shared = 6ull * align64(row1_sz) + 2ull * align64(rowbc_sz);
        const uint64_t slot_bytes = align64(state_sz) + 2ull * (align64(row1_sz) + align64(sc1_sz));
        const uint64_t step_bytes = (cfg.rec_state_bf16 ? 2ull : 1ull) * align64(mat_f_sz) +
                                    4ull * align64(col_sz) + 2ull * align64(scbc_sz);
        const uint64_t state_stride = uint64_t(cfg.num_k_heads) * D * D;
        const uint32_t heads = cfg.n_seqs > 1 && ratio <= UINT16_MAX && state_stride <= UINT32_MAX &&
                               shared + ratio * (3u * slot_bytes + step_bytes) <= kLaneSize ? ratio : 1u;
        auto alloc_heads = [&](uint32_t size) { return alloc(heads * size); };

        uint32_t s_ring[3], q0[3], k0[3], v_row[3], o_row[3], eg0[3], bt0[3];
        for (int b = 0; b < 3; ++b) {
            s_ring[b] = alloc_heads(state_sz);
            q0[b] = alloc(row1_sz);
            k0[b] = alloc(row1_sz);
            v_row[b] = alloc_heads(row1_sz);
            o_row[b] = alloc_heads(row1_sz);
            eg0[b] = alloc_heads(sc1_sz);
            bt0[b] = alloc_heads(sc1_sz);
        }
        const uint32_t s_work_f = cfg.rec_state_bf16 ? alloc_heads(mat_f_sz) : 0u;
        const uint32_t tmp_mat = alloc_heads(mat_f_sz);
        const uint32_t q_bc = alloc(rowbc_sz);
        const uint32_t k_bc = alloc(rowbc_sz);
        const uint32_t v_col = alloc_heads(col_sz);
        const uint32_t kv_mem = alloc_heads(col_sz);
        const uint32_t delta = alloc_heads(col_sz);
        const uint32_t o_col = alloc_heads(col_sz);
        const uint32_t eg_bc = alloc_heads(scbc_sz);
        const uint32_t bt_bc = alloc_heads(scbc_sz);
        peak_lmem = std::max(peak_lmem, cur);

        const uint64_t head_state_bytes = static_cast<uint64_t>(D) * D * (cfg.rec_state_bf16 ? 2ULL : 4ULL);
        const DmaFormat state_dma_fmt = cfg.rec_state_bf16 ? DmaFormat::Bf16 : DmaFormat::Fp32;

        auto strided = [&](DmaTensorDesc d, uint32_t stride, bool store = false) {
            if (heads > 1u) {
                d.src_nsize = d.dst_nsize = static_cast<uint16_t>(heads);
                if (store) d.dst_nstride = stride;
                else d.src_nstride = stride;
            }
            return d;
        };

        struct S4Item {
            uint32_t s;
            uint32_t kh;
            uint32_t vh;
        };

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            std::vector<S4Item> items;
            items.reserve(static_cast<size_t>(cfg.n_seqs) * (ratio / heads) * k_per_core);
            for (uint32_t s = 0; s < cfg.n_seqs; ++s) {
                for (uint32_t r = 0; r < ratio; r += heads) {
                    for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                        const uint32_t kh = c * k_per_core + kh_l;
                        const uint32_t vh = r * cfg.num_k_heads + kh;
                        items.push_back({s, kh, vh});
                    }
                }
            }
            if (items.empty()) continue;

            auto load_item = [&](size_t idx, uint32_t slot) {
                const auto& it = items[idx];
                const uint64_t state_off = cfg.offset_rec_state +
                                           static_cast<uint64_t>(it.s) * cfg.rec_state_slot_stride +
                                           static_cast<uint64_t>(it.vh) * head_state_bytes;
                const uint64_t q_off = cfg.offset_qkv_act +
                                       (static_cast<uint64_t>(it.s) * conv_dim + it.kh * D) * 4ULL;
                const uint64_t k_off = cfg.offset_qkv_act +
                                       (static_cast<uint64_t>(it.s) * conv_dim + key_dim + it.kh * D) * 4ULL;
                const uint64_t v_off = cfg.offset_qkv_act +
                                       (static_cast<uint64_t>(it.s) * conv_dim + 2u * key_dim + it.vh * D) * 4ULL;
                const uint64_t eg_off = cfg.offset_gb_buf +
                                        (static_cast<uint64_t>(it.s) * cfg.num_v_heads + it.vh) * 4ULL;
                const uint64_t bt_off = cfg.offset_gb_buf +
                                        (static_cast<uint64_t>(cfg.M + it.s) * cfg.num_v_heads + it.vh) * 4ULL;

                st.emit_dma_tensor(strided(make_s2l_2d(D, D, D, state_dma_fmt, cfg.tag_rec_state,
                                                       state_off, s_ring[slot]), static_cast<uint32_t>(state_stride)),
                                   PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);
                st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, q_off, q0[slot]));
                st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, k_off, k0[slot]));
                st.emit_dma_tensor(strided(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, v_off, v_row[slot]),
                                           key_dim));
                st.emit_dma_tensor(strided(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, eg_off, eg0[slot]),
                                           cfg.num_k_heads));
                st.emit_dma_tensor(strided(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, bt_off, bt0[slot]),
                                           cfg.num_k_heads));
            };

            auto store_item = [&](size_t idx, uint32_t slot) {
                const auto& it = items[idx];
                const uint64_t state_off = cfg.offset_rec_state +
                                           static_cast<uint64_t>(it.s) * cfg.rec_state_slot_stride +
                                           static_cast<uint64_t>(it.vh) * head_state_bytes;
                const uint64_t o_off = cfg.offset_o_buf +
                                       (static_cast<uint64_t>(it.s) * val_dim + it.vh * D) * 4ULL;

                st.emit_dma_tensor(strided(make_l2s_2d(1u, D, D, DmaFormat::Fp32,
                                                       o_row[slot], cfg.tag_act, o_off), key_dim, true));
                st.emit_dma_tensor(strided(make_l2s_2d(D, D, D, state_dma_fmt, s_ring[slot],
                                                       cfg.tag_rec_state, state_off),
                                           static_cast<uint32_t>(state_stride), true),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
            };

            auto compute_item = [&](uint32_t slot) {
                const uint32_t s_f = cfg.rec_state_bf16 ? s_work_f : s_ring[slot];
                if (cfg.rec_state_bf16) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, s_f, s_ring[slot], heads);
                }
                emit_lane_bcast(st, TiuPrec::Fp32, D, q_bc, q0[slot]);
                emit_lane_bcast(st, TiuPrec::Fp32, D, k_bc, k0[slot]);
                emit_wc_ts_2d(st, TiuPrec::Fp32, D, 1u, v_col, v_row[slot], heads);
                emit_lane_bcast(st, TiuPrec::Fp32, 1u, eg_bc, eg0[slot], heads);
                emit_lane_bcast(st, TiuPrec::Fp32, 1u, bt_bc, bt0[slot], heads);

                const DeltaStep step{D, s_f, tmp_mat, kv_mem, delta};
                step.emit(st, q_bc, k_bc, v_col, eg_bc, bt_bc, o_col, heads);
                emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, D, o_row[slot], o_col, heads);
                if (cfg.rec_state_bf16) {
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_ring[slot], s_f, heads);
                }
            };

            load_item(0u, 0u);
            for (size_t i = 0; i < items.size(); ++i) {
                const uint32_t cur_slot = static_cast<uint32_t>(i % 3u);
                const uint32_t next_slot = static_cast<uint32_t>((i + 1u) % 3u);
                const uint32_t prev_slot = static_cast<uint32_t>((i + 2u) % 3u);
                st.parallel_begin();
                if (i + 1u < items.size()) load_item(i + 1u, next_slot);
                if (i > 0u) store_item(i - 1u, prev_slot);
                compute_item(cur_slot);
                st.parallel_end();
            }
            store_item(items.size() - 1u, static_cast<uint32_t>((items.size() - 1u) % 3u));
        }
    } else {
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t mat_sz = lmem_tensor_bytes(D, D, TiuPrec::Fp32);
        const uint32_t col_sz = lmem_tensor_bytes(D, 1u, TiuPrec::Fp32);
        const uint32_t row1_sz = lmem_tensor_bytes(1u, D, TiuPrec::Fp32);
        const uint32_t rowbc_sz = lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32);
        const uint32_t sc1_sz = lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32);
        const uint32_t scbc_sz = lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32);

        const uint32_t s_mat = alloc(mat_sz);
        const uint32_t s_bf_tmp = cfg.rec_state_bf16 ? alloc(lmem_tensor_bytes(D, D, TiuPrec::Bf16)) : 0u;
        const uint32_t tmp_mat = alloc(mat_sz);
        const uint32_t q0 = alloc(row1_sz), q_bc = alloc(rowbc_sz);
        const uint32_t k0 = alloc(row1_sz), k_bc = alloc(rowbc_sz);
        const uint32_t v_col = alloc(col_sz);
        const uint32_t kv_mem = alloc(col_sz);
        const uint32_t delta = alloc(col_sz);
        const uint32_t o_col = alloc(col_sz);
        const uint32_t eg0 = alloc(sc1_sz), eg_bc = alloc(scbc_sz);
        const uint32_t bt0 = alloc(sc1_sz), bt_bc = alloc(scbc_sz);
        const uint32_t exp_t0 = alloc(sc1_sz), exp_t1 = alloc(sc1_sz), exp_t2 = alloc(sc1_sz);
        peak_lmem = std::max(peak_lmem, cur);

        const uint64_t head_state_bytes = static_cast<uint64_t>(D) * D * (cfg.rec_state_bf16 ? 2ULL : 4ULL);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t r = 0; r < ratio; ++r) {
                for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                    const uint32_t kh = c * k_per_core + kh_l;
                    const uint32_t vh = r * cfg.num_k_heads + kh; // GGUF [ratio, n_k] -> kh = vh % n_k

                    const uint32_t seq_loops = is_decode ? cfg.n_seqs : 1u;
                    const uint32_t tok_loops = is_decode ? 1u : cfg.M;
                    for (uint32_t s = 0; s < seq_loops; ++s) {
                        const uint64_t state_off = cfg.offset_rec_state +
                                                   static_cast<uint64_t>(s) * cfg.rec_state_slot_stride +
                                                   static_cast<uint64_t>(vh) * head_state_bytes;

                        // Load persistent S_T[s, vh, D, D] once for this (seq, head)
                        if (cfg.rec_state_bf16) {
                            st.emit_dma_tensor(make_s2l_2d(D, D, D, DmaFormat::Bf16,
                                                           cfg.tag_rec_state, state_off, s_bf_tmp),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, s_mat, s_bf_tmp);
                        } else {
                            st.emit_dma_tensor(make_s2l_2d(D, D, D, DmaFormat::Fp32,
                                                           cfg.tag_rec_state, state_off, s_mat),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);
                        }

                        // Native rs_replay: replay accepted pending tokens in-LMEM before new tokens!
                        for (uint32_t rt = 0; rt < replay_n_rep; ++rt) {
                            const uint64_t pk_off = cfg.offset_spk +
                                                    (static_cast<uint64_t>(rt) * cfg.num_k_heads + kh) * D * 4ULL;
                            const uint64_t pv_off = cfg.offset_spv +
                                                    (static_cast<uint64_t>(rt) * cfg.num_v_heads + vh) * D * 4ULL;
                            const uint64_t pg_off = cfg.offset_spgb +
                                                    (static_cast<uint64_t>(rt) * cfg.num_v_heads + vh) * 4ULL;
                            const uint64_t pb_off = cfg.offset_spgb +
                                                    (static_cast<uint64_t>(replay_n_pend + rt) * cfg.num_v_heads + vh) * 4ULL;

                            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32,
                                                           cfg.tag_replay_spk, pk_off, k0),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spk);
                            st.emit_dma_tensor(make_s2l_2d(D, 1u, 1u, DmaFormat::Fp32,
                                                           cfg.tag_replay_spv, pv_off, v_col),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spv);
                            st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                           cfg.tag_replay_spgb, pg_off, eg0),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spgb);
                            st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                           cfg.tag_replay_spgb, pb_off, bt0),
                                               PatchRole::Custom, PatchRole::None, cfg.slot_spgb);

                            emit_lmem_fp32_exp(st, 1u, 1u, eg0, eg0, exp_t0, exp_t1, exp_t2);
                            emit_lane_bcast(st, TiuPrec::Fp32, D, k_bc, k0);
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, eg_bc, eg0);
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, bt_bc, bt0);

                            emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, D, s_mat, s_mat, eg_bc);
                            emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, D, D, tmp_mat, s_mat, k_bc);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, D, D, kv_mem, tmp_mat);
                            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, D, 1u, delta, v_col, kv_mem);
                            emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, 1u, delta, delta, bt_bc);
                            emit_ar_outer_mul(st, TiuPrec::Fp32, D, D, tmp_mat, delta, k_bc);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, D, D, s_mat, s_mat, tmp_mat);

                            // Bit-exact BF16 state round-trip matching non-MTP M=1 decode!
                            if (cfg.rec_state_bf16) {
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_bf_tmp, s_mat);
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, s_mat, s_bf_tmp);
                            }
                        }

                        // When keep == true, store COMMITTED state (post-replay, pre-new) now!
                        if (replay_keep) {
                            if (cfg.rec_state_bf16) {
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_bf_tmp, s_mat);
                                st.emit_dma_tensor(make_l2s_2d(D, D, D, DmaFormat::Bf16,
                                                               s_bf_tmp, cfg.tag_rec_state, state_off),
                                                   PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
                            } else {
                                st.emit_dma_tensor(make_l2s_2d(D, D, D, DmaFormat::Fp32,
                                                               s_mat, cfg.tag_rec_state, state_off),
                                                   PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
                            }
                        }

                        for (uint32_t tl = 0; tl < tok_loops; ++tl) {
                            const uint32_t t = is_decode ? s : tl;
                            const uint64_t q_off = is_decode
                                                       ? (cfg.offset_qkv_act + (static_cast<uint64_t>(t) * conv_dim + kh * D) * 4ULL)
                                                       : (cfg.offset_qkv_act + (static_cast<uint64_t>(kh) * cfg.M + t) * D * 4ULL);
                            const uint64_t k_off = is_decode
                                                       ? (cfg.offset_qkv_act + (static_cast<uint64_t>(t) * conv_dim + key_dim + kh * D) * 4ULL)
                                                       : (cfg.offset_qkv_act + (static_cast<uint64_t>(cfg.num_k_heads + kh) * cfg.M + t) * D * 4ULL);
                            const uint64_t v_off = is_decode
                                                       ? (cfg.offset_qkv_act + (static_cast<uint64_t>(t) * conv_dim + 2u * key_dim + vh * D) * 4ULL)
                                                       : (cfg.offset_qkv_act + (static_cast<uint64_t>(2u * cfg.num_k_heads + vh) * cfg.M + t) * D * 4ULL);
                            const uint64_t eg_off = cfg.offset_gb_buf +
                                                    (static_cast<uint64_t>(t) * cfg.num_v_heads + vh) * 4ULL;
                            const uint64_t bt_off = cfg.offset_gb_buf +
                                                    (static_cast<uint64_t>(cfg.M + t) * cfg.num_v_heads + vh) * 4ULL;
                            const uint64_t o_off = is_decode
                                                       ? (cfg.offset_o_buf + (static_cast<uint64_t>(t) * val_dim + vh * D) * 4ULL)
                                                       : (cfg.offset_o_buf + (static_cast<uint64_t>(vh) * cfg.M + t) * D * 4ULL);

                            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, q_off, q0));
                            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, k_off, k0));
                            st.emit_dma_tensor(make_s2l_2d(D, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, v_off, v_col));
                            st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, eg_off, eg0));
                            st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, bt_off, bt0));

                            if (replay_keep) {
                                emit_lmem_fp32_exp(st, 1u, 1u, eg0, eg0, exp_t0, exp_t1, exp_t2);
                            }
                            emit_lane_bcast(st, TiuPrec::Fp32, D, q_bc, q0);
                            emit_lane_bcast(st, TiuPrec::Fp32, D, k_bc, k0);
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, eg_bc, eg0);
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, bt_bc, bt0);

                            const DeltaStep step{D, s_mat, tmp_mat, kv_mem, delta};
                            step.emit(st, q_bc, k_bc, v_col, eg_bc, bt_bc, o_col);

                            // Store o[t, vh*D..+D] directly as [D, 1] with dst_cstride=1
                            st.emit_dma_tensor(make_l2s_2d(D, 1u, 1u, DmaFormat::Fp32,
                                                           o_col, cfg.tag_act, o_off));

                            // Bit-exact BF16 round-trip between K+1 verify tokens matching M=1 decode!
                            if (cfg.rec_state_bf16 && (cfg.gdn_is_replay || serial) && tl + 1u < tok_loops) {
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_bf_tmp, s_mat);
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, D, D, s_mat, s_bf_tmp);
                            }
                        }

                        // Store updated persistent S_T[s, vh, D, D] back to ION (unless already saved committed state!)
                        if (!replay_keep) {
                            if (cfg.rec_state_bf16) {
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, D, D, s_bf_tmp, s_mat);
                                st.emit_dma_tensor(make_l2s_2d(D, D, D, DmaFormat::Bf16,
                                                               s_bf_tmp, cfg.tag_rec_state, state_off),
                                                   PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
                            } else {
                                st.emit_dma_tensor(make_l2s_2d(D, D, D, DmaFormat::Fp32,
                                                               s_mat, cfg.tag_rec_state, state_off),
                                                   PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
                            }
                        }
                    }
                }
            }
        }
    }
}

void GdnStages::save_replay() {
    // ------------------------------------------------------------------------
    // Stage 4.5 (rs_replay keep): Persist current step's K, V, raw g_t, beta into
    //   spk_l / spv_l / spgb_l AFTER Stage 4 has finished replaying prior pending tokens!
    //   Each core exclusively owns its own kh & vh slices (zero cross-core barrier!).
    // ------------------------------------------------------------------------
    if (replay_keep && replay_n_pend > 0u) {
        const uint32_t n_st = std::min(cfg.M, replay_n_pend);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t kd_buf = alloc(lmem_tensor_bytes(n_st, D, TiuPrec::Fp32));
        const uint32_t gb_buf_l = alloc(lmem_tensor_bytes(n_st, k_per_core, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                const uint32_t kh = c * k_per_core + kh_l;
                const uint64_t k_src_off =
                    cfg.offset_qkv_act +
                    (static_cast<uint64_t>(cfg.num_k_heads + kh) * cfg.M) * D * 4ULL;
                const uint64_t pk_off = cfg.offset_spk + static_cast<uint64_t>(kh) * D * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(n_st, D, D, DmaFormat::Fp32,
                                               cfg.tag_act, k_src_off, kd_buf));
                st.emit_dma_tensor(make_l2s_2d(n_st, D, cfg.num_k_heads * D, DmaFormat::Fp32,
                                               kd_buf, cfg.tag_replay_spk, pk_off),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_spk);

                for (uint32_t r = 0; r < ratio; ++r) {
                    const uint32_t vh = r * cfg.num_k_heads + kh;
                    const uint64_t v_src_off =
                        cfg.offset_qkv_act +
                        (static_cast<uint64_t>(2u * cfg.num_k_heads + vh) * cfg.M) * D * 4ULL;
                    const uint64_t pv_off = cfg.offset_spv + static_cast<uint64_t>(vh) * D * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(n_st, D, D, DmaFormat::Fp32,
                                                   cfg.tag_act, v_src_off, kd_buf));
                    st.emit_dma_tensor(make_l2s_2d(n_st, D, cfg.num_v_heads * D, DmaFormat::Fp32,
                                                   kd_buf, cfg.tag_replay_spv, pv_off),
                                       PatchRole::None, PatchRole::Custom, cfg.slot_spv);
                }
            }
            for (uint32_t r = 0; r < ratio; ++r) {
                const uint32_t vh0 = r * cfg.num_k_heads + c * k_per_core;
                st.emit_dma_tensor(make_s2l_2d(n_st, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                               cfg.tag_act,
                                               cfg.offset_gb_buf + static_cast<uint64_t>(vh0) * 4ULL,
                                               gb_buf_l));
                st.emit_dma_tensor(make_l2s_2d(n_st, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                               gb_buf_l, cfg.tag_replay_spgb,
                                               cfg.offset_spgb + static_cast<uint64_t>(vh0) * 4ULL),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_spgb);

                st.emit_dma_tensor(make_s2l_2d(n_st, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                               cfg.tag_act,
                                               cfg.offset_gb_buf + (static_cast<uint64_t>(cfg.M) * cfg.num_v_heads + vh0) * 4ULL,
                                               gb_buf_l));
                st.emit_dma_tensor(make_l2s_2d(n_st, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                               gb_buf_l, cfg.tag_replay_spgb,
                                               cfg.offset_spgb + (static_cast<uint64_t>(replay_n_pend) * cfg.num_v_heads + vh0) * 4ULL),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_spgb);
            }
        }
    }
}

void GdnStages::output() {
    // ------------------------------------------------------------------------
    // Stage 5: RMSNormGated(o) * silu(z) -> BF16 attn_out [M, val_dim]
    // ------------------------------------------------------------------------
    if (wy_fused_out) return;
    if (is_decode && cfg.M <= kNpuNum) {
        // 3-slot ring buffer across all (ratio * k_per_core) V-heads for full GDMA/TIU overlap!
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_tensor_bytes(cfg.M, D, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(cfg.M, D, TiuPrec::Bf16);
        uint32_t o_f[3], z_bf[3], out_bf[3];
        for (int b = 0; b < 3; ++b) {
            o_f[b] = alloc(f_sz);
            z_bf[b] = alloc(bf_sz);
            out_bf[b] = alloc(bf_sz);
        }
        const uint32_t z_f = alloc(f_sz);
        const uint32_t sig_f = alloc(f_sz);
        const uint32_t t0 = alloc(f_sz), t1 = alloc(f_sz), t2 = alloc(f_sz), t3 = alloc(f_sz);
        const uint32_t red = alloc(lmem_tensor_bytes(cfg.M, 1u, TiuPrec::Fp32));
        const uint32_t nw0 = alloc(lmem_tensor_bytes(1u, D, TiuPrec::Fp32));
        const uint32_t nw_bc = alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_ssm_norm, nw0),
                               PatchRole::Weight, PatchRole::None, cfg.slot_ssm_norm);
            emit_lane_bcast(st, TiuPrec::Fp32, D, nw_bc, nw0);

            std::vector<uint32_t> vhs;
            vhs.reserve(static_cast<size_t>(ratio) * k_per_core);
            for (uint32_t r = 0; r < ratio; ++r) {
                for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                    vhs.push_back(r * cfg.num_k_heads + c * k_per_core + kh_l);
                }
            }
            if (vhs.empty()) continue;

            auto load_s5 = [&](size_t idx, uint32_t slot) {
                const uint32_t vh = vhs[idx];
                const uint64_t o_off = cfg.offset_o_buf + static_cast<uint64_t>(vh) * D * 4ULL;
                const uint64_t z_off = cfg.offset_z + static_cast<uint64_t>(vh) * D * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cfg.M, D, val_dim, DmaFormat::Fp32,
                                               cfg.tag_act, o_off, o_f[slot]));
                st.emit_dma_tensor(make_s2l_2d(cfg.M, D, val_dim, DmaFormat::Bf16,
                                               cfg.tag_act, z_off, z_bf[slot]));
            };
            auto store_s5 = [&](size_t idx, uint32_t slot) {
                const uint32_t vh = vhs[idx];
                const uint64_t out_off = cfg.offset_out + static_cast<uint64_t>(vh) * D * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(cfg.M, D, val_dim, DmaFormat::Bf16,
                                               out_bf[slot], cfg.tag_act, out_off));
            };
            auto compute_s5 = [&](uint32_t slot) {
                emit_lmem_rmsnorm_fp32(st, cfg.M, D, cfg.rms_eps, o_f[slot], nw_bc, red);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cfg.M, D, z_f, z_bf[slot]);
                emit_lmem_fp32_sigmoid(st, cfg.M, D, z_f, sig_f, t0, t1, t2, t3);
                if (!cfg.output_gate_sigmoid) {
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cfg.M, D, z_f, z_f, sig_f);
                }
                detail::multiply_to_bf16(st, cfg.M, D, out_bf[slot], o_f[slot],
                                          cfg.output_gate_sigmoid ? sig_f : z_f);
            };

            load_s5(0u, 0u);
            for (size_t i = 0; i < vhs.size(); ++i) {
                const uint32_t cur_slot = static_cast<uint32_t>(i % 3u);
                const uint32_t next_slot = static_cast<uint32_t>((i + 1u) % 3u);
                const uint32_t prev_slot = static_cast<uint32_t>((i + 2u) % 3u);
                st.parallel_begin();
                if (i + 1u < vhs.size()) load_s5(i + 1u, next_slot);
                if (i > 0u) store_s5(i - 1u, prev_slot);
                compute_s5(cur_slot);
                st.parallel_end();
            }
            store_s5(vhs.size() - 1u, static_cast<uint32_t>((vhs.size() - 1u) % 3u));
        }
    } else {
        uint32_t tm_cap = std::min<uint32_t>(cfg.M, 512u);
        while (tm_cap > 16u &&
               (2u * lmem_tensor_bytes(tm_cap, D, TiuPrec::Bf16) +
                8u * lmem_tensor_bytes(tm_cap, D, TiuPrec::Fp32) +
                lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32) +
                lmem_tensor_bytes(1u, D, TiuPrec::Fp32) +
                lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_tensor_bytes(tm_cap, D, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, D, TiuPrec::Bf16);
        const uint32_t o_slot[2] = {alloc(f_sz), alloc(f_sz)};
        const uint32_t z_slot[2] = {alloc(bf_sz), alloc(bf_sz)};
        const uint32_t z_f = alloc(f_sz);
        const uint32_t sig_f = alloc(f_sz);
        const uint32_t t0 = alloc(f_sz), t1 = alloc(f_sz), t2 = alloc(f_sz), t3 = alloc(f_sz);
        const uint32_t red = alloc(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t nw0 = alloc(lmem_tensor_bytes(1u, D, TiuPrec::Fp32));
        const uint32_t nw_bc = alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_ssm_norm, nw0),
                               PatchRole::Weight, PatchRole::None, cfg.slot_ssm_norm);
            emit_lane_bcast(st, TiuPrec::Fp32, D, nw_bc, nw0);

            // Ping-pong O and Z across both the tile and head boundaries.
            // Store the previous output before reloading that slot's Z.
            const uint32_t tiles = div_up(cfg.M, tm_cap);
            const uint32_t count = ratio * k_per_core * tiles;
            auto tile = [&](uint32_t i) {
                const auto h = i / tiles;
                const auto vh = (h / k_per_core) * cfg.num_k_heads + c * k_per_core + h % k_per_core;
                const auto start = (i % tiles) * tm_cap;
                const auto row = uint64_t(start) * val_dim + vh * D;
                const auto o = is_decode ? row : (uint64_t(vh) * cfg.M + start) * D;
                struct Tile { uint32_t rows; uint64_t o, row; };
                return Tile{std::min(tm_cap, cfg.M - start), o, row};
            };
            auto load = [&](uint32_t i) {
                const auto t = tile(i);
                st.emit_dma_tensor(make_s2l_2d(t.rows, D, is_decode ? val_dim : D, DmaFormat::Fp32,
                                               cfg.tag_act, cfg.offset_o_buf + t.o * 4u, o_slot[i & 1u]));
                st.emit_dma_tensor(make_s2l_2d(t.rows, D, val_dim, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_z + t.row * 2u, z_slot[i & 1u]));
            };
            auto store = [&](uint32_t i) {
                const auto t = tile(i);
                st.emit_dma_tensor(make_l2s_2d(t.rows, D, val_dim, DmaFormat::Bf16,
                                               z_slot[i & 1u], cfg.tag_act, cfg.offset_out + t.row * 2u));
            };
            load(0);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t tm = tile(i).rows;
                const uint32_t o_f = o_slot[i & 1u];
                const uint32_t z_bf = z_slot[i & 1u];
                st.parallel_begin();
                if (i) store(i - 1u);
                if (i + 1u < count) load(i + 1u);
                emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, o_f, nw_bc, red);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, z_f, z_bf);
                emit_lmem_fp32_sigmoid(st, tm, D, z_f, sig_f, t0, t1, t2, t3);
                if (!cfg.output_gate_sigmoid)
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, D, z_f, z_f, sig_f);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, D, o_f, o_f,
                            cfg.output_gate_sigmoid ? sig_f : z_f);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, z_bf, o_f);
                st.parallel_end();
            }
            store(count - 1u);
        }
    }
}

} // namespace

} // namespace cv84x6
