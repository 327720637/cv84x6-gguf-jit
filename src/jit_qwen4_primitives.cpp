#include "cv84x6/jit_qwen4_primitives.hpp"
#include "cv84x6/gguf.hpp"
#include "qsa_pool.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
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
        case TiuPrec::Int32: return kEuBytes / 4u;
        case TiuPrec::Bf16:
        case TiuPrec::Int16: return kEuBytes / 2u;
        default:             return kEuBytes;
    }
}

inline uint32_t lmem_tensor_bytes(uint32_t c, uint32_t w, TiuPrec p) {
    uint32_t eb = (p == TiuPrec::Fp32 || p == TiuPrec::Int32) ? 4u
                : (p == TiuPrec::Bf16 || p == TiuPrec::Int16) ? 2u : 1u;
    uint32_t w_eu = align_up(w, kEuBytes / eb);
    return align64(div_up(c, kNpuNum) * w_eu * eb);
}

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

void emit_ar_unary(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                   uint32_t c, uint32_t w, uint32_t dst, uint32_t src, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 1;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src;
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

void emit_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t s0, uint32_t s1_lane_bc) {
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
    a.opd1_addr = s1_lane_bc;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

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
    s.opd2_n_str = 2; // 3 Newton-Raphson iterations
    s.res0_n = static_cast<uint16_t>(n);
    s.res0_c = static_cast<uint16_t>(c);
    s.res0_w = static_cast<uint16_t>(w);
    s.res0_addr = dst;
    s.opd0_addr = src;
    st.emit_sfu(s);
}

void emit_lmem_rmsnorm_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                            uint32_t x_f32, uint32_t gamma_bc, uint32_t red_buf) {
    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf,
                  f32_bits(1.0f / static_cast<float>(w)));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(eps));
    emit_rsqrt_fp32(st, c, 1, red_buf, red_buf);
    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);
    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, gamma_bc);
}

void emit_lmem_neox_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                              uint32_t rotary_dim,
                              uint32_t x_f32, uint32_t y_f32,
                              uint32_t cos_addr, uint32_t sin_addr,
                              bool bcast_cos_c,
                              uint32_t t0, uint32_t t1) {
    const uint32_t half = rotary_dim / 2u;
    const uint32_t half_bytes = half * 4u;
    const uint32_t slices = div_up(c, kNpuNum);

    if (rotary_dim < head_dim) {
        emit_ar_unary(st, ArEuType::Copy, TiuPrec::Fp32, c, head_dim, y_f32, x_f32);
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

    mul_half(t0, x_f32, cos_addr);
    mul_half(t1, x_f32 + half_bytes, sin_addr);
    store_half(ArEuType::Sub, y_f32, t0, t1);

    mul_half(t0, x_f32 + half_bytes, cos_addr);
    mul_half(t1, x_f32, sin_addr);
    store_half(ArEuType::Add, y_f32 + half_bytes, t0, t1);
}

void emit_lmem_norm_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                              uint32_t rotary_dim,
                              uint32_t x_f32, uint32_t y_f32,
                              uint32_t cos_addr, uint32_t sin_addr,
                              bool bcast_cos_c,
                              uint32_t t0, uint32_t t1) {
    const uint32_t half = rotary_dim / 2u;
    const uint32_t slices = div_up(c, kNpuNum);

    if (rotary_dim < head_dim) {
        emit_ar_unary(st, ArEuType::Copy, TiuPrec::Fp32, c, head_dim, y_f32, x_f32);
    }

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

    mul_stride2(t0, x_f32, cos_addr);
    mul_stride2(t1, x_f32 + 4u, sin_addr);
    store_stride2(ArEuType::Sub, y_f32, t0, t1);

    mul_stride2(t0, x_f32, sin_addr);
    mul_stride2(t1, x_f32 + 4u, cos_addr);
    store_stride2(ArEuType::Add, y_f32 + 4u, t0, t1);
}

void emit_lmem_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                         uint32_t rotary_dim, bool interleaved,
                         uint32_t x_f32, uint32_t y_f32,
                         uint32_t cos_addr, uint32_t sin_addr,
                         bool bcast_cos_c, uint32_t t0, uint32_t t1) {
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

void partition_units(uint32_t total, uint32_t num_cores, uint32_t align_unit,
                     uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        out_start[c] = 0;
        out_len[c] = 0;
    }
    uint32_t pos = 0;
    if (align_unit > 1u && total >= num_cores * align_unit && (total % align_unit) == 0) {
        uint32_t blocks = total / align_unit;
        uint32_t base = blocks / num_cores;
        uint32_t rem = blocks % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            out_start[c] = pos;
            out_len[c] = (base + (c < rem ? 1u : 0u)) * align_unit;
            pos += out_len[c];
        }
    } else {
        uint32_t base = total / num_cores;
        uint32_t rem = total % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            out_start[c] = pos;
            out_len[c] = base + (c < rem ? 1u : 0u);
            pos += out_len[c];
        }
    }
    assert(pos == total);
}

inline uint16_t next_msg_id(uint16_t& msg) {
    uint16_t cur = msg;
    msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x1Fu));
    return cur;
}

inline uint32_t hc_plane0_k_bytes(uint32_t k, uint32_t bits) {
    return (bits == 8u) ? k : (k / 2u);
}

inline uint32_t hc_plane1_k_bytes(uint32_t k, uint32_t bits) {
    if (bits == 5u) return k / 8u;
    if (bits == 6u) return k / 4u;
    return 0u;
}

inline bool hc_valid_dq2_bits(uint32_t bits) {
    return bits == 4u || bits == 5u || bits == 6u || bits == 8u;
}

DmaTensorDesc make_s2l_w_u8(uint32_t tn, uint32_t tk_bytes, uint32_t K_bytes,
                            uint8_t tag, uint64_t off, uint32_t n_off, uint32_t k_byte_off,
                            uint32_t dst_lmem) {
    const uint32_t tk_eu = align_up(tk_bytes, kEuBytes);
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

    d.src_addr = make_tagged_addr(tag, off + static_cast<uint64_t>(n_off) * K_bytes + k_byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_q_compact(uint32_t tn, uint32_t ng_tile, uint32_t ng_total,
                                 uint8_t tag, uint64_t off, uint32_t n_off, uint32_t grp_off,
                                 uint32_t dst_lmem, uint16_t sym_zp_bf16) {
    const bool sym2b = (sym_zp_bf16 != 0u);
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
    d.src_addr = make_tagged_addr(
        tag, off + (static_cast<uint64_t>(n_off) * ng_total + grp_off) * elem_b);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

} // namespace

// ============================================================================
// 1. Hyper-Connections (HC) Primitives
// ============================================================================

uint32_t emit_hc_init_4core(MultiCoreCmdBuffer& cmd_buf, const HcInitConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 || cfg.hc_mult < 2u) {
        throw std::invalid_argument("HcInitConfig: invalid M, hidden_size, or hc_mult");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t hc_dim = cfg.hc_mult * cfg.hidden_size;

    uint32_t h_start[kCoreNum], h_len[kCoreNum];
    partition_units(cfg.hidden_size, num_cores, 16u, h_start, h_len);
    const uint32_t max_h = *std::max_element(h_len, h_len + num_cores);

    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 256u);
    while (tm_cap > 16u && lmem_tensor_bytes(tm_cap, max_h, TiuPrec::Bf16) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    const uint32_t buf_addr = 0u;
    const uint32_t peak = lmem_tensor_bytes(tm_cap, max_h, TiuPrec::Bf16);
    if (peak > kLaneSize) {
        throw std::runtime_error("emit_hc_init_4core: LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (h_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t hc0 = h_start[c];
        const uint32_t hl = h_len[c];
        for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
            const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
            const uint64_t in_off =
                cfg.offset_input + (static_cast<uint64_t>(m_off) * cfg.hidden_size + hc0) * 2ULL;
            st.emit_dma_tensor(make_s2l_2d(tm, hl, cfg.hidden_size, DmaFormat::Bf16,
                                           cfg.tag_input, in_off, buf_addr));
            for (uint32_t s = 0; s < cfg.hc_mult; ++s) {
                const uint64_t out_off =
                    cfg.offset_output +
                    (static_cast<uint64_t>(m_off) * hc_dim + static_cast<uint64_t>(s) * cfg.hidden_size + hc0) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(tm, hl, hc_dim, DmaFormat::Bf16,
                                               buf_addr, cfg.tag_output, out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak;
}

uint32_t emit_hc_mix_4core(MultiCoreCmdBuffer& cmd_buf, const HcMixConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 ||
        cfg.hc_mult < 2u || cfg.hc_low_rank == 0 || (cfg.hc_low_rank % 16u) != 0) {
        throw std::invalid_argument("HcMixConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t hc = cfg.hc_mult;
    const uint32_t hc_dim = hc * H;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    uint16_t msg = cfg.base_msg_id;
    uint32_t peak = 0u;

    // Step 1: Grouped RMSNorm over [M, hc, H] -> xn [M, hc * H] BF16 (unless fused into prior HcCombine)
    if (!cfg.skip_grouped_rmsnorm) {
        uint32_t s_start[kCoreNum], s_len[kCoreNum];
        partition_units(hc, num_cores, 1u, s_start, s_len);

        uint32_t tm_cap = std::min<uint32_t>(cfg.M, 128u);
        auto calc_s1 = [&](uint32_t tm) -> uint32_t {
            return lmem_tensor_bytes(tm, H, TiuPrec::Bf16) +
                   lmem_tensor_bytes(tm, H, TiuPrec::Fp32) +
                   lmem_tensor_bytes(tm, 1u, TiuPrec::Fp32) +
                   lmem_tensor_bytes(1u, H, TiuPrec::Fp32) +
                   lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32);
        };
        while (tm_cap > 16u && calc_s1(tm_cap) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
        uint32_t cur = 0u;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_cap, H, TiuPrec::Bf16));
        const uint32_t x_f  = alloc(lmem_tensor_bytes(tm_cap, H, TiuPrec::Fp32));
        const uint32_t red  = alloc(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t wn0  = alloc(lmem_tensor_bytes(1u, H, TiuPrec::Fp32));
        const uint32_t wnbc = alloc(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32));
        peak = std::max(peak, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("emit_hc_mix_4core: Step 1 LMEM overflow");
        }

        for (uint32_t c = 0; c < num_cores; ++c) {
            if (s_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            for (uint32_t si = 0; si < s_len[c]; ++si) {
                const uint32_t s = s_start[c] + si;
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32,
                                               cfg.tag_weights,
                                               cfg.offset_w_norm + static_cast<uint64_t>(s) * H * 4ULL,
                                               wn0));
                emit_lane_bcast(st, TiuPrec::Fp32, H, wnbc, wn0);
                for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                    const uint64_t row_off =
                        (static_cast<uint64_t>(m_off) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, H, hc_dim, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_res_hc + row_off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, x_f, x_bf);
                    emit_lmem_rmsnorm_fp32(st, tm, H, cfg.rms_eps, x_f, wnbc, red);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, x_bf, x_f);
                    st.emit_dma_tensor(make_l2s_2d(tm, H, hc_dim, DmaFormat::Bf16,
                                                   x_bf, cfg.tag_act, cfg.offset_xn + row_off));
                }
            }
        }
        cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
    }

    // Step 2 + Step 3: lo = silu((xn @ w_down^T) * (1 / hc)) (+ optional inject = xn @ w_inject^T)
    // For prefill (M > 16), use K-outer resident-Y FP32 accumulation + in-LMEM SiLU fusion:
    // reads xn [M, hc*H] and w_down_inject ONCE (instead of M/32 weight passes) and eliminates
    // the Step 3 DDR roundtrip & cross-core barrier.
    bool did_fused_s23 = false;
    {
        const uint32_t d_p0 = hc_plane0_k_bytes(hc_dim, cfg.down_bits);
        const uint32_t d_p1 = hc_plane1_k_bytes(hc_dim, cfg.down_bits);
        const uint32_t i_p0 = cfg.has_inject ? hc_plane0_k_bytes(hc_dim, cfg.inject_bits) : 0u;
        const uint32_t i_p1 = cfg.has_inject ? hc_plane1_k_bytes(hc_dim, cfg.inject_bits) : 0u;
        const bool any_split = (d_p1 > 0u || i_p1 > 0u);
        const bool eligible =
            cfg.M > kNpuNum &&
            (cfg.hc_low_rank % (num_cores * kNpuNum)) == 0u &&
            cfg.group_size > 0u && (hc_dim % cfg.group_size) == 0u &&
            hc_valid_dq2_bits(cfg.down_bits) &&
            (!cfg.has_inject || hc_valid_dq2_bits(cfg.inject_bits)) &&
            (!any_split || (hc_dim % 256u) == 0u);

        if (eligible) {
            uint32_t lr_start[kCoreNum], lr_len[kCoreNum];
            partition_units(cfg.hc_low_rank, num_cores, 16u, lr_start, lr_len);
            const uint32_t max_lr = *std::max_element(lr_len, lr_len + num_cores);

            uint32_t s_start[kCoreNum] = {0}, s_len[kCoreNum] = {0};
            uint32_t max_s = 0u;
            if (cfg.has_inject) {
                partition_units(hc, num_cores, 1u, s_start, s_len);
                max_s = *std::max_element(s_len, s_len + num_cores);
            }
            const uint32_t max_n = std::max(max_lr, max_s);

            struct S23Lmem {
                uint32_t y_lo = 0, y_inj = 0, part_f = 0;
                uint32_t scratch_base = 0;
                uint32_t x[2] = {0, 0};
                uint32_t w_lo[2] = {0, 0}, whi_lo[2] = {0, 0}, q_lo[2] = {0, 0};
                uint32_t w_inj[2] = {0, 0}, whi_inj[2] = {0, 0}, q_inj[2] = {0, 0};
                uint32_t u8q = 0, dq = 0;
                // Aliased post-K-loop SiLU buffers (at scratch_base)
                uint32_t sf = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0, lo_bf = 0, inj_bf = 0;
                uint32_t total = 0;
            };

            auto plan_s23 = [&](uint32_t tm, uint32_t tk) -> S23Lmem {
                S23Lmem l;
                uint32_t cur = 0u;
                auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
                const uint32_t y_lo_sz = lmem_tensor_bytes(tm, max_lr, TiuPrec::Fp32);
                l.y_lo = alloc(y_lo_sz);
                if (cfg.has_inject) l.y_inj = alloc(lmem_tensor_bytes(tm, max_s, TiuPrec::Fp32));
                l.part_f = alloc(lmem_tensor_bytes(tm, max_n, TiuPrec::Fp32));
                l.scratch_base = cur;

                // K-loop scratch
                uint32_t kc = cur;
                auto kalloc = [&](uint32_t sz) { uint32_t a = kc; kc += align64(sz); return a; };
                const uint32_t x_sz = lmem_tensor_bytes(tm, tk, TiuPrec::Bf16);
                l.x[0] = kalloc(x_sz);
                l.x[1] = kalloc(x_sz);

                const uint32_t tk_dp0 = hc_plane0_k_bytes(tk, cfg.down_bits);
                const uint32_t tk_dp1 = hc_plane1_k_bytes(tk, cfg.down_bits);
                const uint32_t ng_tile = tk / cfg.group_size;
                const uint32_t wlo_sz = lmem_tensor_bytes(max_lr, tk_dp0, TiuPrec::Int8);
                l.w_lo[0] = kalloc(wlo_sz);
                l.w_lo[1] = kalloc(wlo_sz);
                if (tk_dp1 > 0u) {
                    const uint32_t wh_sz = lmem_tensor_bytes(max_lr, tk_dp1, TiuPrec::Int8);
                    l.whi_lo[0] = kalloc(wh_sz);
                    l.whi_lo[1] = kalloc(wh_sz);
                }
                const uint32_t qlo_sz = align64(div_up(max_lr, kNpuNum) * ng_tile * 4u);
                l.q_lo[0] = kalloc(qlo_sz);
                l.q_lo[1] = kalloc(qlo_sz);

                if (cfg.has_inject) {
                    const uint32_t tk_ip0 = hc_plane0_k_bytes(tk, cfg.inject_bits);
                    const uint32_t tk_ip1 = hc_plane1_k_bytes(tk, cfg.inject_bits);
                    const uint32_t winj_sz = lmem_tensor_bytes(max_s, tk_ip0, TiuPrec::Int8);
                    l.w_inj[0] = kalloc(winj_sz);
                    l.w_inj[1] = kalloc(winj_sz);
                    if (tk_ip1 > 0u) {
                        const uint32_t wh_sz = lmem_tensor_bytes(max_s, tk_ip1, TiuPrec::Int8);
                        l.whi_inj[0] = kalloc(wh_sz);
                        l.whi_inj[1] = kalloc(wh_sz);
                    }
                    const uint32_t qinj_sz = align64(div_up(max_s, kNpuNum) * ng_tile * 4u);
                    l.q_inj[0] = kalloc(qinj_sz);
                    l.q_inj[1] = kalloc(qinj_sz);
                }
                if (any_split || is_mxfp4_weight(cfg.down_bits, cfg.down_sym_zp) ||
                    (cfg.has_inject && is_mxfp4_weight(cfg.inject_bits, cfg.inject_sym_zp))) {
                    l.u8q = kalloc(lmem_tensor_bytes(max_n, tk, TiuPrec::Int8));
                }
                l.dq = kalloc(lmem_tensor_bytes(max_n, tk, TiuPrec::Bf16));

                // Post-K-loop SiLU scratch (aliases K-loop scratch!)
                uint32_t sc = cur;
                auto salloc = [&](uint32_t sz) { uint32_t a = sc; sc += align64(sz); return a; };
                l.sf = salloc(y_lo_sz);
                l.t0 = salloc(y_lo_sz);
                l.t1 = salloc(y_lo_sz);
                l.t2 = salloc(y_lo_sz);
                l.t3 = salloc(y_lo_sz);
                l.lo_bf = salloc(lmem_tensor_bytes(tm, max_lr, TiuPrec::Bf16));
                if (cfg.has_inject) l.inj_bf = salloc(lmem_tensor_bytes(tm, max_s, TiuPrec::Bf16));

                l.total = std::max(kc, sc);
                return l;
            };

            uint32_t chosen_tm = 0u, chosen_tk = 0u;
            S23Lmem lmem;
            for (uint32_t cand_tm : {512u, 256u, 128u, 64u, 32u, 16u}) {
                const uint32_t tm = std::min(cand_tm, cfg.M);
                if (tm == 0u) continue;
                for (uint32_t cand_tk : {512u, 256u, 128u, 64u}) {
                    if (cand_tk > hc_dim || (cand_tk % cfg.group_size) != 0u || (hc_dim % cand_tk) != 0u) continue;
                    if (any_split && (cand_tk % 256u) != 0u) continue;
                    S23Lmem cand = plan_s23(tm, cand_tk);
                    if (cand.total <= kLaneSize) {
                        chosen_tm = tm;
                        chosen_tk = cand_tk;
                        lmem = cand;
                        break;
                    }
                }
                if (chosen_tm > 0u) break;
            }

            if (chosen_tm > 0u) {
                did_fused_s23 = true;
                peak = std::max(peak, lmem.total);
                const uint32_t ng_total = hc_dim / cfg.group_size;
                const uint32_t num_k = hc_dim / chosen_tk;
                const uint32_t ng_tile = chosen_tk / cfg.group_size;
                const uint64_t down_p1_base = cfg.offset_w_down_hi
                                                  ? cfg.offset_w_down_hi
                                                  : (cfg.offset_w_down + static_cast<uint64_t>(cfg.hc_low_rank) * d_p0);
                const uint64_t inj_p1_base = cfg.offset_w_inject_hi
                                                 ? cfg.offset_w_inject_hi
                                                 : (cfg.offset_w_inject + static_cast<uint64_t>(hc) * i_p0);

                for (uint32_t c = 0; c < num_cores; ++c) {
                    if (lr_len[c] == 0u && s_len[c] == 0u) continue;
                    auto& st = cmd_buf.core(c);
                    const uint32_t l0 = lr_start[c], ll = lr_len[c];
                    const uint32_t s0 = s_start[c], sl = s_len[c];

                    for (uint32_t m_off = 0u; m_off < cfg.M; m_off += chosen_tm) {
                        const uint32_t tm = std::min(chosen_tm, cfg.M - m_off);

                        auto load_k = [&](uint32_t k_idx) {
                            const uint32_t buf = k_idx & 1u;
                            const uint32_t k_off = k_idx * chosen_tk;
                            const uint32_t grp_off = k_off / cfg.group_size;
                            const uint64_t x_off = cfg.offset_xn +
                                (static_cast<uint64_t>(m_off) * hc_dim + k_off) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tm, chosen_tk, hc_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, x_off, lmem.x[buf]));
                            if (ll > 0u) {
                                const uint32_t tk_p0 = hc_plane0_k_bytes(chosen_tk, cfg.down_bits);
                                const uint32_t k_p0 = hc_plane0_k_bytes(k_off, cfg.down_bits);
                                st.emit_dma_tensor(make_s2l_w_u8(ll, tk_p0, d_p0, cfg.tag_weights,
                                                                 cfg.offset_w_down, l0, k_p0, lmem.w_lo[buf]));
                                if (d_p1 > 0u) {
                                    const uint32_t tk_p1 = hc_plane1_k_bytes(chosen_tk, cfg.down_bits);
                                    const uint32_t k_p1 = hc_plane1_k_bytes(k_off, cfg.down_bits);
                                    st.emit_dma_tensor(make_s2l_w_u8(ll, tk_p1, d_p1, cfg.tag_weights,
                                                                     down_p1_base, l0, k_p1, lmem.whi_lo[buf]));
                                }
                                st.emit_dma_tensor(make_s2l_q_compact(ll, ng_tile, ng_total, cfg.tag_weights,
                                                                      cfg.offset_q_down, l0, grp_off,
                                                                      lmem.q_lo[buf], cfg.down_sym_zp));
                            }
                            if (cfg.has_inject && sl > 0u) {
                                const uint32_t tk_p0 = hc_plane0_k_bytes(chosen_tk, cfg.inject_bits);
                                const uint32_t k_p0 = hc_plane0_k_bytes(k_off, cfg.inject_bits);
                                st.emit_dma_tensor(make_s2l_w_u8(sl, tk_p0, i_p0, cfg.tag_weights,
                                                                 cfg.offset_w_inject, s0, k_p0, lmem.w_inj[buf]));
                                if (i_p1 > 0u) {
                                    const uint32_t tk_p1 = hc_plane1_k_bytes(chosen_tk, cfg.inject_bits);
                                    const uint32_t k_p1 = hc_plane1_k_bytes(k_off, cfg.inject_bits);
                                    st.emit_dma_tensor(make_s2l_w_u8(sl, tk_p1, i_p1, cfg.tag_weights,
                                                                     inj_p1_base, s0, k_p1, lmem.whi_inj[buf]));
                                }
                                st.emit_dma_tensor(make_s2l_q_compact(sl, ng_tile, ng_total, cfg.tag_weights,
                                                                      cfg.offset_q_inject, s0, grp_off,
                                                                      lmem.q_inj[buf], cfg.inject_sym_zp));
                            }
                        };

                        load_k(0u);
                        for (uint32_t k_idx = 0u; k_idx < num_k; ++k_idx) {
                            const uint32_t buf = k_idx & 1u;
                            st.parallel_begin();
                            if (k_idx + 1u < num_k) load_k(k_idx + 1u);
                            if (ll > 0u) {
                                emit_dequant_weight_tile_lmem(st, ll, chosen_tk, cfg.group_size,
                                                              cfg.down_bits, false,
                                                              lmem.w_lo[buf], lmem.whi_lo[buf],
                                                              lmem.u8q, lmem.q_lo[buf], lmem.dq,
                                                              cfg.down_sym_zp, false, hc_dim);
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, ll, ll, chosen_tk,
                                                     lmem.x[buf], lmem.dq,
                                                     (k_idx == 0u) ? lmem.y_lo : lmem.part_f,
                                                     TiuPrec::Fp32, false));
                                if (k_idx > 0u) {
                                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, ll,
                                                lmem.y_lo, lmem.y_lo, lmem.part_f);
                                }
                            }
                            if (cfg.has_inject && sl > 0u) {
                                emit_dequant_weight_tile_lmem(st, sl, chosen_tk, cfg.group_size,
                                                              cfg.inject_bits, false,
                                                              lmem.w_inj[buf], lmem.whi_inj[buf],
                                                              lmem.u8q, lmem.q_inj[buf], lmem.dq,
                                                              cfg.inject_sym_zp, false, hc_dim);
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, sl, sl, chosen_tk,
                                                     lmem.x[buf], lmem.dq,
                                                     (k_idx == 0u) ? lmem.y_inj : lmem.part_f,
                                                     TiuPrec::Fp32, false));
                                if (k_idx > 0u) {
                                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, sl,
                                                lmem.y_inj, lmem.y_inj, lmem.part_f);
                                }
                            }
                            st.parallel_end();
                        }

                        // Fused Step 3: lo = silu(y_lo * (1 / hc)) directly in LMEM
                        if (ll > 0u) {
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, ll,
                                          lmem.y_lo, lmem.y_lo, f32_bits(inv_hc));
                            emit_lmem_fp32_sigmoid(st, tm, ll, lmem.y_lo, lmem.sf,
                                                   lmem.t0, lmem.t1, lmem.t2, lmem.t3);
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, ll,
                                        lmem.y_lo, lmem.y_lo, lmem.sf);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, ll, lmem.lo_bf, lmem.y_lo);
                            const uint64_t lo_off = cfg.offset_lo +
                                (static_cast<uint64_t>(m_off) * cfg.hc_low_rank + l0) * 2ULL;
                            st.emit_dma_tensor(make_l2s_2d(tm, ll, cfg.hc_low_rank, DmaFormat::Bf16,
                                                           lmem.lo_bf, cfg.tag_act, lo_off));
                        }
                        if (cfg.has_inject && sl > 0u) {
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, sl, lmem.inj_bf, lmem.y_inj);
                            const uint64_t inj_off = cfg.offset_inject +
                                (static_cast<uint64_t>(m_off) * hc + s0) * 2ULL;
                            st.emit_dma_tensor(make_l2s_2d(tm, sl, hc, DmaFormat::Bf16,
                                                           lmem.inj_bf, cfg.tag_act, inj_off));
                        }
                    }
                }
                cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
            }
        }
    }

    if (!did_fused_s23) {
    // Fallback Step 2 (M <= 16 decode or non-eligible shapes): Shared-input projections
    {
        Dq2MultiMatMulConfig mm;
        mm.M = cfg.M;
        mm.K = hc_dim;
        mm.tag_input = cfg.tag_act;
        mm.offset_input = cfg.offset_xn;
        mm.emit_barriers = false;

        Dq2MultiProjSpec p_down;
        p_down.N = cfg.hc_low_rank;
        p_down.group_size = cfg.group_size;
        p_down.weight_bits = cfg.down_bits;
        p_down.sym_zp_bf16 = cfg.down_sym_zp;
        p_down.tag_output = cfg.tag_act;
        p_down.offset_output = cfg.offset_lo;
        p_down.tag_weight = cfg.tag_weights;
        p_down.tag_scale_zp = cfg.tag_weights;
        p_down.offset_weight = cfg.offset_w_down;
        p_down.offset_weight_hi = cfg.offset_w_down_hi;
        p_down.offset_scale_zp = cfg.offset_q_down;
        mm.projs.push_back(p_down);

        if (cfg.has_inject) {
            Dq2MultiProjSpec p_inj;
            p_inj.N = hc;
            p_inj.group_size = cfg.group_size;
            p_inj.weight_bits = cfg.inject_bits;
            p_inj.sym_zp_bf16 = cfg.inject_sym_zp;
            p_inj.tag_output = cfg.tag_act;
            p_inj.offset_output = cfg.offset_inject;
            p_inj.tag_weight = cfg.tag_weights;
            p_inj.tag_scale_zp = cfg.tag_weights;
            p_inj.offset_weight = cfg.offset_w_inject;
            p_inj.offset_weight_hi = cfg.offset_w_inject_hi;
            p_inj.offset_scale_zp = cfg.offset_q_inject;
            mm.projs.push_back(p_inj);
        }
        peak = std::max(peak, emit_dq2_multi_matmul_4core(cmd_buf, mm));
        cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
    }

    // Step 3: lo = silu(lo * (1 / hc)) in-place on [M, hc_low_rank] BF16
    {
        uint32_t lr_start[kCoreNum], lr_len[kCoreNum];
        partition_units(cfg.hc_low_rank, num_cores, 16u, lr_start, lr_len);
        const uint32_t max_lr = *std::max_element(lr_len, lr_len + num_cores);

        uint32_t tm_cap = std::min<uint32_t>(cfg.M, 256u);
        auto calc_s3 = [&](uint32_t tm) -> uint32_t {
            return lmem_tensor_bytes(tm, max_lr, TiuPrec::Bf16) +
                   6u * lmem_tensor_bytes(tm, max_lr, TiuPrec::Fp32);
        };
        while (tm_cap > 16u && calc_s3(tm_cap) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
        uint32_t cur = 0u;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t fsz = lmem_tensor_bytes(tm_cap, max_lr, TiuPrec::Fp32);
        const uint32_t bf = alloc(lmem_tensor_bytes(tm_cap, max_lr, TiuPrec::Bf16));
        const uint32_t xf = alloc(fsz);
        const uint32_t sf = alloc(fsz);
        const uint32_t t0 = alloc(fsz), t1 = alloc(fsz), t2 = alloc(fsz), t3 = alloc(fsz);
        peak = std::max(peak, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            if (lr_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            const uint32_t w = lr_len[c];
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                const uint64_t off = cfg.offset_lo +
                    (static_cast<uint64_t>(m_off) * cfg.hc_low_rank + lr_start[c]) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, w, cfg.hc_low_rank, DmaFormat::Bf16,
                                               cfg.tag_act, off, bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, w, xf, bf);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, w, xf, xf, f32_bits(inv_hc));
                emit_lmem_fp32_sigmoid(st, tm, w, xf, sf, t0, t1, t2, t3);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, w, xf, xf, sf);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, w, bf, xf);
                st.emit_dma_tensor(make_l2s_2d(tm, w, cfg.hc_low_rank, DmaFormat::Bf16,
                                               bf, cfg.tag_act, off));
            }
        }
        cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
    }
    } // !did_fused_s23

    // Step 4 + Step 5: Fused gate projection & gated stream collapse directly in LMEM!
    //   mixed[m, d] = (1 / hc) * sum_{s=0}^{hc-1} xn[m, s, d] * sigmoid(lo[m] @ w_up[s, d]^T)
    // Eliminates the full [M, hc * H] gate DDR write/read and the Step 4->5 cross-core barrier.
    bool did_fused_s45 = false;
    {
        const uint32_t K_up = cfg.hc_low_rank;
        const uint32_t u_p0 = hc_plane0_k_bytes(K_up, cfg.up_bits);
        const uint32_t u_p1 = hc_plane1_k_bytes(K_up, cfg.up_bits);
        const bool eligible_s45 =
            cfg.group_streams &&
            cfg.M > 1u &&
            (H % (num_cores * kNpuNum)) == 0u &&
            cfg.group_size > 0u && (K_up % cfg.group_size) == 0u &&
            hc_valid_dq2_bits(cfg.up_bits) &&
            (u_p1 == 0u || (K_up % 256u) == 0u);

        if (eligible_s45) {
            uint32_t h_start[kCoreNum], h_len[kCoreNum];
            partition_units(H, num_cores, 16u, h_start, h_len);
            const uint32_t max_h = *std::max_element(h_len, h_len + num_cores);
            const uint32_t ng_up = K_up / cfg.group_size;
            const bool decode_path = (cfg.M <= kNpuNum);

            struct S45Lmem {
                uint32_t lo_bf = 0;
                uint32_t w[2] = {0, 0}, whi[2] = {0, 0}, q[2] = {0, 0};
                uint32_t u8q = 0, dq = 0;
                uint32_t xn_bf[2] = {0, 0};
                uint32_t out_bf[2] = {0, 0};
                uint32_t acc_f = 0, xn_f = 0, sig_row_f = 0;
                uint32_t gate_f = 0, sig_f = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0;
                uint32_t total = 0;
            };

            auto plan_s45 = [&](uint32_t tm, uint32_t tw) -> S45Lmem {
                S45Lmem l;
                uint32_t cur = 0u;
                auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
                l.lo_bf = alloc(lmem_tensor_bytes(tm, K_up, TiuPrec::Bf16));
                const uint32_t w_sz = lmem_tensor_bytes(tw, u_p0, TiuPrec::Int8);
                l.w[0] = alloc(w_sz);
                l.w[1] = alloc(w_sz);
                if (u_p1 > 0u) {
                    const uint32_t wh_sz = lmem_tensor_bytes(tw, u_p1, TiuPrec::Int8);
                    l.whi[0] = alloc(wh_sz);
                    l.whi[1] = alloc(wh_sz);
                }
                if (u_p1 > 0u || is_mxfp4_weight(cfg.up_bits, cfg.up_sym_zp)) {
                    l.u8q = alloc(lmem_tensor_bytes(tw, K_up, TiuPrec::Int8));
                }
                const uint32_t q_sz = align64(div_up(tw, kNpuNum) * ng_up * 4u);
                l.q[0] = alloc(q_sz);
                l.q[1] = alloc(q_sz);
                l.dq = alloc(lmem_tensor_bytes(tw, K_up, TiuPrec::Bf16));

                const uint32_t xbf_sz = lmem_tensor_bytes(tm, tw, TiuPrec::Bf16);
                l.xn_bf[0] = alloc(xbf_sz);
                l.xn_bf[1] = alloc(xbf_sz);
                l.out_bf[0] = alloc(xbf_sz);
                l.out_bf[1] = alloc(xbf_sz);

                const uint32_t row_f_sz = lmem_tensor_bytes(tm, tw, TiuPrec::Fp32);
                l.acc_f = alloc(row_f_sz);
                l.xn_f = alloc(row_f_sz);
                if (decode_path) {
                    l.sig_row_f = alloc(row_f_sz);
                    const uint32_t tf_sz = lmem_tensor_bytes(tw, tm, TiuPrec::Fp32);
                    l.gate_f = alloc(tf_sz);
                    l.sig_f = alloc(tf_sz);
                    l.t0 = alloc(tf_sz);
                    l.t1 = alloc(tf_sz);
                    l.t2 = alloc(tf_sz);
                    l.t3 = alloc(tf_sz);
                } else {
                    l.gate_f = alloc(row_f_sz);
                    l.sig_f = alloc(row_f_sz);
                    l.sig_row_f = l.sig_f;
                    l.t0 = alloc(row_f_sz);
                    l.t1 = alloc(row_f_sz);
                    l.t2 = alloc(row_f_sz);
                    l.t3 = alloc(row_f_sz);
                }
                l.total = cur;
                return l;
            };

            std::vector<uint32_t> tm_cands;
            if (decode_path) {
                tm_cands.push_back(cfg.M);
            } else {
                for (uint32_t c : {512u, 256u, 128u, 64u, 32u, 16u}) {
                    uint32_t v = std::min(c, cfg.M);
                    if (v > 0u && std::find(tm_cands.begin(), tm_cands.end(), v) == tm_cands.end()) {
                        tm_cands.push_back(v);
                    }
                }
            }
            std::vector<uint32_t> tw_cands;
            for (uint32_t c : {512u, 256u, 128u, 64u, 32u, 16u}) {
                uint32_t v = std::min(c, max_h);
                if (v > 0u && (v % kNpuNum) == 0u && (max_h % v) == 0u &&
                    std::find(tw_cands.begin(), tw_cands.end(), v) == tw_cands.end()) {
                    tw_cands.push_back(v);
                }
            }
            for (uint32_t c : {512u, 256u, 128u, 64u, 32u, 16u}) {
                uint32_t v = std::min(c, max_h);
                if (v > 0u && std::find(tw_cands.begin(), tw_cands.end(), v) == tw_cands.end()) {
                    tw_cands.push_back(v);
                }
            }

            uint32_t chosen_tm = 0u, chosen_tw = 0u;
            S45Lmem lmem;
            for (uint32_t tm : tm_cands) {
                for (uint32_t tw : tw_cands) {
                    S45Lmem cand = plan_s45(tm, tw);
                    if (cand.total <= kLaneSize) {
                        chosen_tm = tm;
                        chosen_tw = tw;
                        lmem = cand;
                        break;
                    }
                }
                if (chosen_tm > 0u) break;
            }

            if (chosen_tm > 0u) {
                did_fused_s45 = true;
                peak = std::max(peak, lmem.total);
                const uint64_t up_p1_base = cfg.offset_w_up + static_cast<uint64_t>(hc_dim) * u_p0;

                for (uint32_t c = 0; c < num_cores; ++c) {
                    if (h_len[c] == 0u) continue;
                    auto& st = cmd_buf.core(c);
                    const uint32_t hl = h_len[c];
                    const uint32_t num_tw = div_up(hl, chosen_tw);
                    const uint32_t total_steps = num_tw * hc;

                    for (uint32_t m_off = 0u; m_off < cfg.M; m_off += chosen_tm) {
                        const uint32_t tm = std::min(chosen_tm, cfg.M - m_off);
                        // Load lo [tm, K_up] ONCE for all (tw, s) tiles
                        st.emit_dma_tensor(make_s2l_2d(tm, K_up, K_up, DmaFormat::Bf16,
                                                       cfg.tag_act,
                                                       cfg.offset_lo + static_cast<uint64_t>(m_off) * K_up * 2ULL,
                                                       lmem.lo_bf));

                        auto load_step = [&](uint32_t step) {
                            const uint32_t tw_idx = step / hc;
                            const uint32_t s = step % hc;
                            const uint32_t buf = step & 1u;
                            const uint32_t local_h = tw_idx * chosen_tw;
                            const uint32_t tw = std::min(chosen_tw, hl - local_h);
                            const uint32_t d0 = h_start[c] + local_h;
                            const uint32_t n_row = s * H + d0;
                            st.emit_dma_tensor(make_s2l_w_u8(tw, u_p0, u_p0, cfg.tag_weights,
                                                             cfg.offset_w_up, n_row, 0u, lmem.w[buf]));
                            if (u_p1 > 0u) {
                                st.emit_dma_tensor(make_s2l_w_u8(tw, u_p1, u_p1, cfg.tag_weights,
                                                                 up_p1_base, n_row, 0u, lmem.whi[buf]));
                            }
                            st.emit_dma_tensor(make_s2l_q_compact(tw, ng_up, ng_up, cfg.tag_weights,
                                                                  cfg.offset_q_up, n_row, 0u,
                                                                  lmem.q[buf], cfg.up_sym_zp));
                            const uint64_t xn_off = cfg.offset_xn +
                                (static_cast<uint64_t>(m_off) * hc_dim + n_row) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tm, tw, hc_dim, DmaFormat::Bf16,
                                                           cfg.tag_act, xn_off, lmem.xn_bf[buf]));
                        };

                        auto store_tw = [&](uint32_t tw_idx) {
                            const uint32_t local_h = tw_idx * chosen_tw;
                            const uint32_t tw = std::min(chosen_tw, hl - local_h);
                            const uint32_t d0 = h_start[c] + local_h;
                            const uint64_t out_off = cfg.offset_mixed +
                                (static_cast<uint64_t>(m_off) * H + d0) * 2ULL;
                            st.emit_dma_tensor(make_l2s_2d(tm, tw, H, DmaFormat::Bf16,
                                                           lmem.out_bf[tw_idx & 1u], cfg.tag_act, out_off));
                        };

                        load_step(0u);
                        for (uint32_t step = 0u; step < total_steps; ++step) {
                            const uint32_t tw_idx = step / hc;
                            const uint32_t s = step % hc;
                            const uint32_t buf = step & 1u;
                            const uint32_t local_h = tw_idx * chosen_tw;
                            const uint32_t tw = std::min(chosen_tw, hl - local_h);

                            st.parallel_begin();
                            if (step + 1u < total_steps) load_step(step + 1u);
                            if (s == 0u && tw_idx > 0u) store_tw(tw_idx - 1u);

                            emit_dequant_weight_tile_lmem(st, tw, K_up, cfg.group_size,
                                                          cfg.up_bits, false,
                                                          lmem.w[buf], lmem.whi[buf],
                                                          lmem.u8q, lmem.q[buf], lmem.dq,
                                                          cfg.up_sym_zp);
                            if (decode_path) {
                                // Full 16-lane utilization: dq [tw, K_up] @ lo [tm, K_up]^T -> [tw, tm] F32
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tw, tm, tm, K_up,
                                                     lmem.dq, lmem.lo_bf, lmem.gate_f,
                                                     TiuPrec::Fp32, false));
                                emit_lmem_fp32_sigmoid(st, tw, tm, lmem.gate_f, lmem.sig_f,
                                                       lmem.t0, lmem.t1, lmem.t2, lmem.t3);
                                CwBcDesc tr;
                                tr.tsk_eu_typ = CwBcEuType::WcTs;
                                tr.opt_res0_prec = TiuPrec::Fp32;
                                tr.res0_n = 1;
                                tr.res0_c = static_cast<uint16_t>(tm);
                                tr.res0_h = 1;
                                tr.res0_w = static_cast<uint16_t>(tw);
                                tr.opd0_c = static_cast<uint16_t>(tw);
                                tr.opd0_w = static_cast<uint16_t>(tm);
                                tr.res0_addr = lmem.sig_row_f;
                                tr.opd0_addr = lmem.sig_f;
                                st.emit_cw_bc(tr);
                            } else {
                                st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tw, tw, K_up,
                                                     lmem.lo_bf, lmem.dq, lmem.gate_f,
                                                     TiuPrec::Fp32, false));
                                emit_lmem_fp32_sigmoid(st, tm, tw, lmem.gate_f, lmem.sig_f,
                                                       lmem.t0, lmem.t1, lmem.t2, lmem.t3);
                            }
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, lmem.xn_f, lmem.xn_bf[buf]);
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw,
                                        lmem.xn_f, lmem.xn_f, lmem.sig_row_f);
                            if (s == 0u) {
                                emit_ar_unary(st, ArEuType::Copy, TiuPrec::Fp32, tm, tw, lmem.acc_f, lmem.xn_f);
                            } else {
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw,
                                            lmem.acc_f, lmem.acc_f, lmem.xn_f);
                            }
                            if (s + 1u == hc) {
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw,
                                              lmem.acc_f, lmem.acc_f, f32_bits(inv_hc));
                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw,
                                             lmem.out_bf[tw_idx & 1u], lmem.acc_f);
                            }
                            st.parallel_end();
                        }
                        store_tw(num_tw - 1u);
                    }
                }
            }
        }
    }

    if (!did_fused_s45) {
    // Fallback Step 4: gate [M, hc * H] = lo [M, hc_lr] @ w_up^T
    {
        Dq2MatMulConfig up_cfg;
        up_cfg.M = cfg.M;
        up_cfg.K = cfg.hc_low_rank;
        up_cfg.N = hc_dim;
        up_cfg.group_size = cfg.group_size;
        up_cfg.weight_bits = cfg.up_bits;
        up_cfg.sym_zp_bf16 = cfg.up_sym_zp;
        up_cfg.tag_input = cfg.tag_act;
        up_cfg.offset_input = cfg.offset_lo;
        up_cfg.tag_output = cfg.tag_act;
        up_cfg.offset_output = cfg.offset_gate;
        up_cfg.tag_weight = cfg.tag_weights;
        up_cfg.tag_scale_zp = cfg.tag_weights;
        up_cfg.offset_weight = cfg.offset_w_up;
        up_cfg.offset_scale_zp = cfg.offset_q_up;
        up_cfg.emit_barriers = false;
        auto tiling = emit_dq2_matmul_4core(cmd_buf, up_cfg);
        peak = std::max(peak, tiling.peak_lmem_bytes_per_lane);
        cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
    }

    // Fallback Step 5: Gated stream collapse (GGML_OP_DSV4_HC_PRE)
    {
        uint32_t h_start[kCoreNum], h_len[kCoreNum];
        partition_units(H, num_cores, 16u, h_start, h_len);
        const uint32_t max_h = *std::max_element(h_len, h_len + num_cores);
        const uint32_t tw_cap = std::min<uint32_t>(max_h, 512u);

        uint32_t tm_cap = std::min<uint32_t>(cfg.M, 128u);
        const bool folded = cfg.group_streams && cfg.M == 1 && hc <= 16 &&
                            max_h >= kNpuNum && H % kNpuNum == 0;
        auto calc_s5 = [&](uint32_t tm) -> uint32_t {
            return 2u * lmem_tensor_bytes(tm, tw_cap, TiuPrec::Bf16) +
                   7u * lmem_tensor_bytes(tm, tw_cap, TiuPrec::Fp32);
        };
        while (tm_cap > 16u && calc_s5(tm_cap) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
        uint32_t cur = 0u;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t bsz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Bf16);
        const uint32_t fsz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32);
        const uint32_t xn_bf = alloc(bsz);
        const uint32_t gt_bf = alloc(bsz);
        const uint32_t acc_f = alloc(fsz);
        const uint32_t xn_f  = alloc(fsz);
        const uint32_t gt_f  = alloc(fsz);
        const uint32_t t0    = alloc(fsz), t1 = alloc(fsz), t2 = alloc(fsz), t3 = alloc(fsz);
        peak = std::max(peak, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("emit_hc_mix_4core: Step 5 LMEM overflow");
        }

        for (uint32_t c = 0; c < num_cores; ++c) {
            if (h_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            for (uint32_t local_h = 0; local_h < h_len[c]; local_h += tw_cap) {
                const uint32_t tw = std::min(tw_cap, h_len[c] - local_h);
                const uint32_t d0 = h_start[c] + local_h;
                for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                    if (folded && tw % kNpuNum == 0) {
                        const uint32_t w = tw / kNpuNum;
                        const uint32_t rows = kNpuNum * hc;
                        const uint32_t stride = align_up(w, kEuBytes / 4) * 4;
                        if (stride * hc <= fsz && align_up(w, kEuBytes / 2) * 2 * hc <= bsz) {
                            auto load_streams = [&](uint64_t base, uint32_t dst) {
                                auto d = make_s2l_2d(kNpuNum, w, w, DmaFormat::Bf16,
                                                      cfg.tag_act, base + d0 * 2ull, dst);
                                d.src_nsize = d.dst_nsize = static_cast<uint16_t>(hc);
                                d.src_nstride = H;
                                st.emit_dma_tensor(d);
                            };
                            load_streams(cfg.offset_gate, gt_bf);
                            st.parallel_begin();
                            load_streams(cfg.offset_xn, xn_bf);
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, rows, w, gt_f, gt_bf);
                            emit_lmem_fp32_sigmoid(st, rows, w, gt_f, t0, t1, t2, t3, gt_f);
                            st.parallel_end();
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, rows, w, xn_f, xn_bf);
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, rows, w, xn_f, xn_f, t0);
                            for (uint32_t s = 1; s < hc; ++s)
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w,
                                            xn_f, xn_f, xn_f + s * stride);
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w, xn_f, xn_f,
                                          f32_bits(inv_hc));
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w, xn_bf, xn_f);
                            st.emit_dma_tensor(make_l2s_2d(kNpuNum, w, w, DmaFormat::Bf16, xn_bf,
                                                           cfg.tag_act, cfg.offset_mixed + d0 * 2ull));
                            continue;
                        }
                    }
                    for (uint32_t s = 0; s < hc; ++s) {
                        const uint64_t s_off =
                            (static_cast<uint64_t>(m_off) * hc_dim + static_cast<uint64_t>(s) * H + d0) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(tm, tw, hc_dim, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_xn + s_off, xn_bf));
                        st.emit_dma_tensor(make_s2l_2d(tm, tw, hc_dim, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_gate + s_off, gt_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, xn_f, xn_bf);
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, gt_f, gt_bf);
                        emit_lmem_fp32_sigmoid(st, tm, tw, gt_f, t0, t1, t2, t3, gt_f);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, xn_f, xn_f, t0);
                        if (s == 0u) {
                            emit_ar_unary(st, ArEuType::Copy, TiuPrec::Fp32, tm, tw, acc_f, xn_f);
                        } else {
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, acc_f, acc_f, xn_f);
                        }
                    }
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, acc_f, acc_f, f32_bits(inv_hc));
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, xn_bf, acc_f);
                    const uint64_t out_off =
                        cfg.offset_mixed + (static_cast<uint64_t>(m_off) * H + d0) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(tm, tw, H, DmaFormat::Bf16,
                                                   xn_bf, cfg.tag_act, out_off));
                }
            }
        }
    }
    } // !did_fused_s45

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
    }
    return peak;
}

uint32_t emit_hc_combine_4core(MultiCoreCmdBuffer& cmd_buf, const HcCombineConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 || cfg.hc_mult < 2u) {
        throw std::invalid_argument("HcCombineConfig: invalid M, hidden_size, or hc_mult");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t hc = cfg.hc_mult;
    const uint32_t hc_dim = hc * H;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    uint32_t s_start[kCoreNum], s_len[kCoreNum];
    partition_units(hc, num_cores, 1u, s_start, s_len);

    const bool ping_pong = (cfg.M > kNpuNum);
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, ping_pong ? 32u : 64u);
    auto calc_lmem = [&](uint32_t tm, bool pp) -> uint32_t {
        const uint32_t mul = pp ? 2u : 1u;
        uint32_t sz = mul * (3u + (cfg.fuse_next_rmsnorm ? 1u : 0u)) * lmem_tensor_bytes(tm, H, TiuPrec::Bf16) +
                      2u * lmem_tensor_bytes(tm, H, TiuPrec::Fp32) +
                      mul * lmem_tensor_bytes(tm, 1u, TiuPrec::Bf16) +
                      7u * lmem_tensor_bytes(tm, 1u, TiuPrec::Fp32);
        if (cfg.fuse_next_rmsnorm) {
            sz += lmem_tensor_bytes(1u, H, TiuPrec::Fp32) +
                  lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32);
        }
        return sz;
    };
    bool use_pp = ping_pong;
    if (use_pp) {
        while (tm_cap > 16u && calc_lmem(tm_cap, true) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
        if (calc_lmem(tm_cap, true) > kLaneSize || div_up(cfg.M, tm_cap) < 2u) {
            use_pp = false;
            tm_cap = std::min<uint32_t>(cfg.M, 64u);
        }
    }
    if (!use_pp) {
        while (tm_cap > 16u && calc_lmem(tm_cap, false) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
    }

    uint32_t cur = 0u;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bsz_h = lmem_tensor_bytes(tm_cap, H, TiuPrec::Bf16);
    const uint32_t fsz_h = lmem_tensor_bytes(tm_cap, H, TiuPrec::Fp32);
    const uint32_t col_bf = lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Bf16);
    const uint32_t col_sz = lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32);

    uint32_t res_bf[2] = {0, 0}, blk_bf[2] = {0, 0}, inj_bf[2] = {0, 0};
    uint32_t out_res_bf[2] = {0, 0}, out_xn_bf[2] = {0, 0};
    if (use_pp) {
        res_bf[0] = alloc(bsz_h); res_bf[1] = alloc(bsz_h);
        blk_bf[0] = alloc(bsz_h); blk_bf[1] = alloc(bsz_h);
        out_res_bf[0] = alloc(bsz_h); out_res_bf[1] = alloc(bsz_h);
        if (cfg.fuse_next_rmsnorm) {
            out_xn_bf[0] = alloc(bsz_h); out_xn_bf[1] = alloc(bsz_h);
        }
        inj_bf[0] = alloc(col_bf); inj_bf[1] = alloc(col_bf);
    } else {
        res_bf[0] = alloc(bsz_h);
        blk_bf[0] = alloc(bsz_h);
        out_res_bf[0] = res_bf[0];
        out_xn_bf[0] = res_bf[0];
        inj_bf[0] = alloc(col_bf);
    }
    const uint32_t res_f  = alloc(fsz_h);
    const uint32_t blk_f  = alloc(fsz_h);
    const uint32_t inj_f  = alloc(col_sz);
    const uint32_t w_col  = alloc(col_sz);
    const uint32_t t0     = alloc(col_sz), t1 = alloc(col_sz), t2 = alloc(col_sz), t3 = alloc(col_sz);
    const uint32_t red    = alloc(col_sz);
    const uint32_t wn0    = cfg.fuse_next_rmsnorm ? alloc(lmem_tensor_bytes(1u, H, TiuPrec::Fp32)) : 0u;
    const uint32_t wnbc   = cfg.fuse_next_rmsnorm ? alloc(lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32)) : 0u;
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_hc_combine_4core: LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (s_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t si = 0; si < s_len[c]; ++si) {
            const uint32_t s = s_start[c] + si;
            if (cfg.fuse_next_rmsnorm) {
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32,
                                               cfg.tag_next_norm_w,
                                               cfg.offset_next_norm_w + static_cast<uint64_t>(s) * H * 4ULL,
                                               wn0));
                emit_lane_bcast(st, TiuPrec::Fp32, H, wnbc, wn0);
            }
            if (use_pp) {
                const uint32_t num_tiles = div_up(cfg.M, tm_cap);
                auto load_tile = [&](uint32_t t_idx) {
                    const uint32_t b = t_idx & 1u;
                    const uint32_t m_off = t_idx * tm_cap;
                    const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                    const uint64_t inj_off = cfg.offset_inject + (static_cast<uint64_t>(m_off) * hc + s) * 2ULL;
                    const uint64_t blk_off = cfg.offset_block_out + static_cast<uint64_t>(m_off) * H * 2ULL;
                    const uint64_t hc_off = (static_cast<uint64_t>(m_off) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, 1u, hc, DmaFormat::Bf16, cfg.tag_act, inj_off, inj_bf[b]));
                    st.emit_dma_tensor(make_s2l_2d(tm, H, H, DmaFormat::Bf16, cfg.tag_act, blk_off, blk_bf[b]));
                    st.emit_dma_tensor(make_s2l_2d(tm, H, hc_dim, DmaFormat::Bf16, cfg.tag_act, cfg.offset_res_hc + hc_off, res_bf[b]));
                };
                auto store_tile = [&](uint32_t t_idx) {
                    const uint32_t b = t_idx & 1u;
                    const uint32_t m_off = t_idx * tm_cap;
                    const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                    const uint64_t hc_off = (static_cast<uint64_t>(m_off) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(tm, H, hc_dim, DmaFormat::Bf16, out_res_bf[b], cfg.tag_act, cfg.offset_res_out + hc_off));
                    if (cfg.fuse_next_rmsnorm) {
                        st.emit_dma_tensor(make_l2s_2d(tm, H, hc_dim, DmaFormat::Bf16, out_xn_bf[b], cfg.tag_act, cfg.offset_next_xn + hc_off));
                    }
                };
                load_tile(0u);
                for (uint32_t t_idx = 0u; t_idx < num_tiles; ++t_idx) {
                    const uint32_t b = t_idx & 1u;
                    const uint32_t m_off = t_idx * tm_cap;
                    const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                    st.parallel_begin();
                    if (t_idx + 1u < num_tiles) load_tile(t_idx + 1u);
                    if (t_idx > 0u) store_tile(t_idx - 1u);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, 1u, inj_f, inj_bf[b]);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, inj_f, inj_f, f32_bits(inv_hc));
                    emit_lmem_fp32_sigmoid(st, tm, 1u, inj_f, w_col, t0, t1, t2, t3);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, w_col, w_col, f32_bits(2.0f));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, blk_f, blk_bf[b]);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, res_f, res_bf[b]);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, blk_f, blk_f, w_col);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, H, res_f, res_f, blk_f);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, out_res_bf[b], res_f);
                    if (cfg.fuse_next_rmsnorm) {
                        emit_lmem_rmsnorm_fp32(st, tm, H, cfg.next_rms_eps, res_f, wnbc, red);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, out_xn_bf[b], res_f);
                    }
                    st.parallel_end();
                }
                store_tile(num_tiles - 1u);
            } else {
                for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                    const uint64_t inj_off =
                        cfg.offset_inject + (static_cast<uint64_t>(m_off) * hc + s) * 2ULL;
                    const uint64_t blk_off =
                        cfg.offset_block_out + static_cast<uint64_t>(m_off) * H * 2ULL;
                    const uint64_t hc_off =
                        (static_cast<uint64_t>(m_off) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;

                    // w_col = 2.0 * sigmoid(inject_raw[m, s] * (1 / hc))
                    st.emit_dma_tensor(make_s2l_2d(tm, 1u, hc, DmaFormat::Bf16,
                                                   cfg.tag_act, inj_off, inj_bf[0]));
                    st.parallel_begin();
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, 1u, inj_f, inj_bf[0]);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, inj_f, inj_f, f32_bits(inv_hc));
                    emit_lmem_fp32_sigmoid(st, tm, 1u, inj_f, w_col, t0, t1, t2, t3);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, w_col, w_col, f32_bits(2.0f));

                    // res_out[s] = res_in[s] + block_out * w_col
                    st.emit_dma_tensor(make_s2l_2d(tm, H, H, DmaFormat::Bf16,
                                                   cfg.tag_act, blk_off, blk_bf[0]));
                    st.emit_dma_tensor(make_s2l_2d(tm, H, hc_dim, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_res_hc + hc_off, res_bf[0]));
                    st.parallel_end();
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, blk_f, blk_bf[0]);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, res_f, res_bf[0]);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, blk_f, blk_f, w_col);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, H, res_f, res_f, blk_f);

                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, res_bf[0], res_f);
                    st.emit_dma_tensor(make_l2s_2d(tm, H, hc_dim, DmaFormat::Bf16,
                                                   res_bf[0], cfg.tag_act, cfg.offset_res_out + hc_off));

                    if (cfg.fuse_next_rmsnorm) {
                        emit_lmem_rmsnorm_fp32(st, tm, H, cfg.next_rms_eps, res_f, wnbc, red);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, res_bf[0], res_f);
                        st.emit_dma_tensor(make_l2s_2d(tm, H, hc_dim, DmaFormat::Bf16,
                                                       res_bf[0], cfg.tag_act, cfg.offset_next_xn + hc_off));
                    }
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

void hc_mix_ref_f32(const float* res_hc, const float* w_norm,
                    const float* w_down, const float* w_up, const float* w_inject,
                    uint32_t M, uint32_t hidden, uint32_t hc, uint32_t hc_lr, float eps,
                    float* out_mixed, float* out_inject_raw) {
    const uint32_t hc_dim = hc * hidden;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<float> xn(static_cast<size_t>(M) * hc_dim, 0.0f);

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s = 0; s < hc; ++s) {
            const float* src = res_hc + (static_cast<size_t>(m) * hc + s) * hidden;
            const float* wn  = w_norm + static_cast<size_t>(s) * hidden;
            float* dst       = xn.data() + (static_cast<size_t>(m) * hc + s) * hidden;
            double ss = 0.0;
            for (uint32_t d = 0; d < hidden; ++d) ss += static_cast<double>(src[d]) * src[d];
            float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / hidden) + eps);
            for (uint32_t d = 0; d < hidden; ++d) dst[d] = src[d] * inv_rms * wn[d];
        }
    }

    std::vector<float> lo(static_cast<size_t>(M) * hc_lr, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        const float* xrow = xn.data() + static_cast<size_t>(m) * hc_dim;
        for (uint32_t r = 0; r < hc_lr; ++r) {
            const float* wrow = w_down + static_cast<size_t>(r) * hc_dim;
            double acc = 0.0;
            for (uint32_t k = 0; k < hc_dim; ++k) acc += static_cast<double>(xrow[k]) * wrow[k];
            float v = static_cast<float>(acc) * inv_hc;
            lo[static_cast<size_t>(m) * hc_lr + r] = v / (1.0f + std::exp(-v));
        }
        if (w_inject && out_inject_raw) {
            for (uint32_t s = 0; s < hc; ++s) {
                const float* wrow = w_inject + static_cast<size_t>(s) * hc_dim;
                double acc = 0.0;
                for (uint32_t k = 0; k < hc_dim; ++k) acc += static_cast<double>(xrow[k]) * wrow[k];
                out_inject_raw[static_cast<size_t>(m) * hc + s] = static_cast<float>(acc);
            }
        }
    }

    for (uint32_t m = 0; m < M; ++m) {
        const float* xrow = xn.data() + static_cast<size_t>(m) * hc_dim;
        const float* lrow = lo.data() + static_cast<size_t>(m) * hc_lr;
        float* mrow = out_mixed + static_cast<size_t>(m) * hidden;
        std::fill(mrow, mrow + hidden, 0.0f);
        for (uint32_t s = 0; s < hc; ++s) {
            for (uint32_t d = 0; d < hidden; ++d) {
                const uint32_t row_idx = s * hidden + d;
                const float* wrow = w_up + static_cast<size_t>(row_idx) * hc_lr;
                double g = 0.0;
                for (uint32_t r = 0; r < hc_lr; ++r) g += static_cast<double>(lrow[r]) * wrow[r];
                float sig = 1.0f / (1.0f + std::exp(-static_cast<float>(g)));
                mrow[d] += xrow[row_idx] * sig;
            }
        }
        for (uint32_t d = 0; d < hidden; ++d) mrow[d] *= inv_hc;
    }
}

void hc_combine_ref_f32(const float* res_hc, const float* block_out, const float* inject_raw,
                        uint32_t M, uint32_t hidden, uint32_t hc,
                        float* out_res_hc) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (uint32_t m = 0; m < M; ++m) {
        const float* b = block_out + static_cast<size_t>(m) * hidden;
        for (uint32_t s = 0; s < hc; ++s) {
            float inj = inject_raw[static_cast<size_t>(m) * hc + s] * inv_hc;
            float w = 2.0f / (1.0f + std::exp(-inj));
            const float* rin = res_hc + (static_cast<size_t>(m) * hc + s) * hidden;
            float* rout = out_res_hc + (static_cast<size_t>(m) * hc + s) * hidden;
            for (uint32_t d = 0; d < hidden; ++d) {
                rout[d] = rin[d] + b[d] * w;
            }
        }
    }
}

// ============================================================================
// 2. QSA Compressed Indexer + Sparse KV Gather Primitives
// ============================================================================

uint32_t emit_qsa_indexer_prep_4core(MultiCoreCmdBuffer& cmd_buf, const QsaIndexerPrepConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 ||
        cfg.idx_n_heads == 0 || cfg.idx_head_dim == 0 || (cfg.idx_head_dim % 32u) != 0) {
        throw std::invalid_argument("QsaIndexerPrepConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t D = cfg.idx_head_dim;
    const uint32_t R = (cfg.rotary_dim > 0 && cfg.rotary_dim <= D) ? cfg.rotary_dim : D;
    const uint32_t half_R = R / 2u;
    const uint32_t q_dim = cfg.idx_n_heads * D;
    uint16_t msg = cfg.base_msg_id;
    uint32_t peak = 0u;

    // Step 1: q_idx_raw = input @ index_q_proj^T, k_raw = input @ index_k_proj^T
    if (cfg.weights_are_bf16) {
        Bf16MatMulConfig mq;
        mq.M = cfg.M;
        mq.K = cfg.hidden_size;
        mq.N = q_dim;
        mq.tag_input = cfg.tag_act;
        mq.offset_input = cfg.offset_input;
        mq.tag_output = cfg.tag_act;
        mq.offset_output = cfg.offset_q_idx;
        mq.tag_weight = cfg.tag_weights;
        mq.offset_weight = cfg.offset_q_proj_w;
        mq.emit_barriers = false;
        peak = std::max(peak, emit_bf16_matmul_4core(cmd_buf, mq));

        Bf16MatMulConfig mk = mq;
        mk.N = D;
        mk.offset_output = cfg.offset_k_raw;
        mk.offset_weight = cfg.offset_k_proj_w;
        peak = std::max(peak, emit_bf16_matmul_4core(cmd_buf, mk));
    } else {
        Dq2MultiMatMulConfig mm;
        mm.M = cfg.M;
        mm.K = cfg.hidden_size;
        mm.tag_input = cfg.tag_act;
        mm.offset_input = cfg.offset_input;
        mm.emit_barriers = false;

        Dq2MultiProjSpec pq;
        pq.N = q_dim;
        pq.group_size = cfg.group_size;
        pq.weight_bits = cfg.q_bits;
        pq.sym_zp_bf16 = cfg.q_sym_zp;
        pq.tag_output = cfg.tag_act;
        pq.offset_output = cfg.offset_q_idx;
        pq.tag_weight = cfg.tag_weights;
        pq.tag_scale_zp = cfg.tag_weights;
        pq.offset_weight = cfg.offset_q_proj_w;
        pq.offset_scale_zp = cfg.offset_q_proj_q;
        mm.projs.push_back(pq);

        Dq2MultiProjSpec pk;
        pk.N = D;
        pk.group_size = cfg.group_size;
        pk.weight_bits = cfg.k_bits;
        pk.sym_zp_bf16 = cfg.k_sym_zp;
        pk.tag_output = cfg.tag_act;
        pk.offset_output = cfg.offset_k_raw;
        pk.tag_weight = cfg.tag_weights;
        pk.tag_scale_zp = cfg.tag_weights;
        pk.offset_weight = cfg.offset_k_proj_w;
        pk.offset_scale_zp = cfg.offset_k_proj_q;
        mm.projs.push_back(pk);

        peak = std::max(peak, emit_dq2_multi_matmul_4core(cmd_buf, mm));
    }
    cmd_buf.emit_all_cores_barrier(next_msg_id(msg));

    // Step 2: Per-head RMSNorm + IMRoPE in-place on q_idx [M, idx_n_heads, D]
    {
        uint32_t h_start[kCoreNum], h_len[kCoreNum];
        partition_units(cfg.idx_n_heads, num_cores, 1u, h_start, h_len);

        uint32_t tm_cap = std::min<uint32_t>(cfg.M, 128u);
        auto calc_s2 = [&](uint32_t tm) -> uint32_t {
            return lmem_tensor_bytes(tm, D, TiuPrec::Bf16) +
                   2u * lmem_tensor_bytes(tm, D, TiuPrec::Fp32) +
                   lmem_tensor_bytes(tm, 1u, TiuPrec::Fp32) +
                   4u * lmem_tensor_bytes(tm, half_R, TiuPrec::Fp32) +
                   lmem_tensor_bytes(1u, D, TiuPrec::Fp32) +
                   lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32);
        };
        while (tm_cap > 16u && calc_s2(tm_cap) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
        uint32_t cur = 0u;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t q_bf   = alloc(lmem_tensor_bytes(tm_cap, D, TiuPrec::Bf16));
        const uint32_t q_f    = alloc(lmem_tensor_bytes(tm_cap, D, TiuPrec::Fp32));
        const uint32_t q_rot  = alloc(lmem_tensor_bytes(tm_cap, D, TiuPrec::Fp32));
        const uint32_t red    = alloc(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t cos_a  = alloc(lmem_tensor_bytes(tm_cap, half_R, TiuPrec::Fp32));
        const uint32_t sin_a  = alloc(lmem_tensor_bytes(tm_cap, half_R, TiuPrec::Fp32));
        const uint32_t t0     = alloc(lmem_tensor_bytes(tm_cap, half_R, TiuPrec::Fp32));
        const uint32_t t1     = alloc(lmem_tensor_bytes(tm_cap, half_R, TiuPrec::Fp32));
        const uint32_t qn0    = alloc(lmem_tensor_bytes(1u, D, TiuPrec::Fp32));
        const uint32_t qnbc   = alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        peak = std::max(peak, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("emit_qsa_indexer_prep_4core: Step 2 LMEM overflow");
        }

        for (uint32_t c = 0; c < num_cores; ++c) {
            if (h_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_q_norm_w, qn0));
            emit_lane_bcast(st, TiuPrec::Fp32, D, qnbc, qn0);
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                const uint64_t cs_off = static_cast<uint64_t>(m_off) * half_R * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                               cfg.tag_rope, cfg.offset_rope_cos + cs_off, cos_a));
                st.emit_dma_tensor(make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                               cfg.tag_rope, cfg.offset_rope_sin + cs_off, sin_a));
                for (uint32_t hi = 0; hi < h_len[c]; ++hi) {
                    const uint32_t h = h_start[c] + hi;
                    const uint64_t q_off =
                        cfg.offset_q_idx + (static_cast<uint64_t>(m_off) * q_dim + static_cast<uint64_t>(h) * D) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, D, q_dim, DmaFormat::Bf16,
                                                   cfg.tag_act, q_off, q_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, q_f, q_bf);
                    emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, q_f, qnbc, red);
                    emit_lmem_rope_fp32(st, tm, D, R, cfg.rope_interleaved, q_f, q_rot,
                                        cos_a, sin_a, /*bcast_cos_c=*/false, t0, t1);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, q_bf, q_rot);
                    st.emit_dma_tensor(make_l2s_2d(tm, D, q_dim, DmaFormat::Bf16,
                                                   q_bf, cfg.tag_act, q_off));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
    }
    return peak;
}

uint32_t emit_qsa_indexer_score_4core(MultiCoreCmdBuffer& cmd_buf, const QsaIndexerScoreConfig& cfg) {
    if (cfg.M == 0 || cfg.n_pool == 0 || cfg.idx_n_heads == 0 ||
        cfg.idx_head_dim == 0 || (cfg.idx_head_dim % 16u) != 0) {
        throw std::invalid_argument("QsaIndexerScoreConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t D = cfg.idx_head_dim;
    const uint32_t q_stride = cfg.idx_n_heads * D;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

    uint32_t p_start[kCoreNum], p_len[kCoreNum];
    partition_units(cfg.n_pool, num_cores, 16u, p_start, p_len);
    const uint32_t max_p = *std::max_element(p_len, p_len + num_cores);

    const uint32_t heads = cfg.idx_n_heads;
    const bool decode = cfg.group_heads && cfg.M == 1 && heads <= kEuBytes / sizeof(float);
    const bool batch = cfg.group_heads && cfg.M >= kNpuNum && heads <= 8;
    const uint32_t factor = batch || decode ? heads : 1u;
    uint32_t tp_cap = std::min<uint32_t>(max_p, decode ? 1024u : 256u);
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
    auto calc_lmem = [&](uint32_t tm, uint32_t tp) -> uint32_t {
        return lmem_tensor_bytes(factor * tm, D, TiuPrec::Bf16) +
               lmem_tensor_bytes(tp, D, TiuPrec::Bf16) +
               2u * lmem_tensor_bytes(tm, tp, TiuPrec::Fp32) +
               lmem_tensor_bytes(factor * tm, tp, TiuPrec::Fp32);
    };
    while (tp_cap > 32u && calc_lmem(tm_cap, tp_cap) > kLaneSize) tp_cap /= 2u;
    while (tm_cap > 16u && calc_lmem(tm_cap, tp_cap) > kLaneSize) tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);

    uint32_t cur = 0u;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t q_bf   = alloc(lmem_tensor_bytes(factor * tm_cap, D, TiuPrec::Bf16));
    const uint32_t k_bf   = alloc(lmem_tensor_bytes(tp_cap, D, TiuPrec::Bf16));
    const uint32_t acc_f  = alloc(lmem_tensor_bytes(tm_cap, tp_cap, TiuPrec::Fp32));
    const uint32_t tmp_f  = alloc(lmem_tensor_bytes(factor * tm_cap, tp_cap, TiuPrec::Fp32));
    const uint32_t mask_f = alloc(lmem_tensor_bytes(tm_cap, tp_cap, TiuPrec::Fp32));
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_qsa_indexer_score_4core: LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (p_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        if (decode) {
            st.emit_dma_tensor(make_s2l_2d(heads, D, D, DmaFormat::Bf16, cfg.tag_q_idx,
                                           cfg.offset_q_idx, q_bf));
        }
        for (uint32_t lp = 0; lp < p_len[c]; lp += tp_cap) {
            const uint32_t tp = std::min(tp_cap, p_len[c] - lp);
            const uint32_t p0 = p_start[c] + lp;

            // Load pooled keys [tp, D] BF16 once for all M query tiles
            st.emit_dma_tensor(make_s2l_2d(tp, D, D, DmaFormat::Bf16,
                                           cfg.tag_k_pool,
                                           cfg.offset_k_pool + static_cast<uint64_t>(p0) * D * 2ULL,
                                           k_bf));

            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                if (decode) {
                    // A single [pool, D] x [heads, D]^T evaluates all heads.
                    // Every row occupies one EU. Accumulate columns in order
                    // before transposing the result back to [1, pool].
                    st.emit_mm2(make_mm2(Mm2EuType::NT, tp, heads, heads, D, k_bf, q_bf,
                                         tmp_f, TiuPrec::Fp32));
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tp, heads,
                                  tmp_f, tmp_f, f32_bits(0.0f));
                    emit_ar_zero_f32(st, tp, 1u, mask_f);
                    for (uint32_t h = 0; h < heads; ++h)
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tp, 1u,
                                    mask_f, mask_f, tmp_f + h * 4u);
                    CwBcDesc tr;
                    tr.tsk_eu_typ = CwBcEuType::WcTs;
                    tr.opt_res0_prec = TiuPrec::Fp32;
                    tr.res0_n = tr.res0_c = tr.res0_h = tr.opd0_w = 1;
                    tr.res0_w = tr.opd0_c = static_cast<uint16_t>(tp);
                    tr.res0_addr = acc_f;
                    tr.opd0_addr = mask_f;
                    st.emit_cw_bc(tr);
                } else if (batch && tm % kNpuNum == 0) {
                    // Reorder independent rows with the DMA strides. A head
                    // then owns exactly tm / lanes contiguous rows per lane.
                    auto d = make_s2l_2d(tm, D, q_stride, DmaFormat::Bf16, cfg.tag_q_idx,
                                          cfg.offset_q_idx + uint64_t(m_off) * q_stride * 2, q_bf);
                    d.src_nsize = d.dst_nsize = static_cast<uint16_t>(heads);
                    d.src_nstride = D;
                    st.emit_dma_tensor(d);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, tm * heads, tp, tp, D,
                                         q_bf, k_bf, tmp_f, TiuPrec::Fp32));
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm * heads, tp, tmp_f,
                                  tmp_f, f32_bits(0.0f));
                    emit_ar_zero_f32(st, tm, tp, acc_f);
                    const uint32_t stride = tm / kNpuNum * align_up(tp, kEuBytes / 4u) * 4;
                    for (uint32_t h = 0; h < heads; ++h)
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tp,
                                    acc_f, acc_f, tmp_f + h * stride);
                } else {
                    emit_ar_zero_f32(st, tm, tp, acc_f);
                    for (uint32_t h = 0; h < cfg.idx_n_heads; ++h) {
                        const uint64_t q_off =
                            cfg.offset_q_idx +
                            (static_cast<uint64_t>(m_off) * q_stride + static_cast<uint64_t>(h) * D) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(tm, D, q_stride, DmaFormat::Bf16,
                                                       cfg.tag_q_idx, q_off, q_bf));
                        st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tp, tp, D,
                                             q_bf, k_bf, tmp_f, TiuPrec::Fp32, /*res_add=*/false));
                        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tp, tmp_f, tmp_f, f32_bits(0.0f));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tp, acc_f, acc_f, tmp_f);
                    }
                }
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tp, acc_f, acc_f, f32_bits(inv_sqrt_d));
                const uint64_t m_byte_off =
                    (static_cast<uint64_t>(m_off) * cfg.n_pool + p0) * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, tp, cfg.n_pool, DmaFormat::Fp32,
                                               cfg.tag_mask, cfg.offset_pool_mask + m_byte_off, mask_f));
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tp, acc_f, acc_f, mask_f);
                st.emit_dma_tensor(make_l2s_2d(tm, tp, cfg.n_pool, DmaFormat::Fp32,
                                               acc_f, cfg.tag_scores, cfg.offset_scores + m_byte_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

std::vector<QsaGroupSelection> qsa_select_top_k_groups(
    const float* scores_f32,
    const int32_t* pool_idxs,
    const int32_t* tail_idxs,
    uint32_t M,
    uint32_t n_pool,
    uint32_t kpool,
    uint32_t top_k_tokens,
    uint32_t n_kv_sentinel,
    uint32_t n_group) {
    if (M == 0 || kpool < 2u || n_group == 0 || (n_pool && (!scores_f32 || !pool_idxs))) {
        throw std::invalid_argument("qsa_select_top_k_groups: invalid parameters");
    }
    const uint32_t top_k_pools = std::min<uint32_t>(n_pool, top_k_tokens / kpool);
    const uint32_t n_tail = kpool - 1u;
    const uint32_t n_groups = (M + n_group - 1u) / n_group;

    std::vector<QsaGroupSelection> result(n_groups);
    std::vector<uint64_t> order(n_pool);
    std::vector<std::vector<uint32_t>> tok_cells(n_group);
    // Dense membership bytes are faster than sorting repeated physical
    // rows. Track touched blocks separately so a long empty prefix or
    // padded context does not require a full scan for each group.
    const bool compact = n_group <= 8u && n_kv_sentinel <= (1u << 20);
    std::vector<uint8_t> members(compact ? n_kv_sentinel : 0u);
    std::vector<uint64_t> occupied((members.size() + 63u) / 64u);
    std::vector<uint8_t> flags;

    for (uint32_t g = 0; g < n_groups; ++g) {
        auto& gs = result[g];
        gs.tok_begin = g * n_group;
        gs.tok_count = std::min(n_group, M - gs.tok_begin);

        std::vector<uint32_t> union_cells;
        union_cells.reserve(static_cast<size_t>(gs.tok_count) * (top_k_pools * kpool + n_tail));

        for (uint32_t ti = 0; ti < gs.tok_count; ++ti) {
            const uint32_t m = gs.tok_begin + ti;
            auto& tc = tok_cells[ti];
            if (!compact) {
                tc.clear();
                tc.reserve(top_k_pools * kpool + n_tail);
            }
            auto include = [&](int32_t id) {
                if (id < 0 || uint32_t(id) >= n_kv_sentinel) return;
                const uint32_t cell = uint32_t(id);
                if (compact) {
                    members[cell] |= uint8_t(1u << ti);
                    occupied[cell >> 6] |= uint64_t(1) << (cell & 63u);
                } else {
                    tc.push_back(cell);
                }
            };
            detail::select_qsa_row(scores_f32, pool_idxs, tail_idxs, m, n_pool, kpool,
                                   top_k_pools, order, include);
            if (compact) continue;
            std::sort(tc.begin(), tc.end());
            tc.erase(std::unique(tc.begin(), tc.end()), tc.end());
            union_cells.insert(union_cells.end(), tc.begin(), tc.end());
        }

        if (compact) {
            flags.clear();
            for (size_t word = 0; word < occupied.size(); ++word) {
                uint64_t live = occupied[word];
                while (live) {
                    const uint32_t cell = uint32_t(word * 64 + __builtin_ctzll(live));
                    union_cells.push_back(cell);
                    flags.push_back(members[cell]);
                    members[cell] = 0;
                    live &= live - 1;
                }
                occupied[word] = 0;
            }
        } else {
            std::sort(union_cells.begin(), union_cells.end());
            union_cells.erase(std::unique(union_cells.begin(), union_cells.end()), union_cells.end());
        }

        gs.n_selected = static_cast<uint32_t>(union_cells.size());
        gs.n_sel_aligned = std::max<uint32_t>(64u, align_up(std::max<uint32_t>(1u, gs.n_selected), 64u));
        gs.cells = std::move(union_cells);

        // Coalesce adjacent sorted cell indices into maximal contiguous runs
        gs.runs.clear();
        uint32_t dst_pos = 0u;
        for (size_t i = 0; i < gs.cells.size();) {
            uint32_t start = gs.cells[i];
            size_t j = i + 1u;
            while (j < gs.cells.size() && gs.cells[j] == gs.cells[j - 1u] + 1u) {
                ++j;
            }
            uint32_t len = static_cast<uint32_t>(j - i);
            gs.runs.push_back(QsaCellRun{start, len, dst_pos});
            dst_pos += len;
            i = j;
        }

        // Build exact local FP32 attention mask [tok_count, n_sel_aligned]
        gs.local_mask.assign(static_cast<size_t>(gs.tok_count) * gs.n_sel_aligned, -1e9f);
        if (compact) {
            for (uint32_t ti = 0; ti < gs.tok_count; ++ti) {
                auto* dst = gs.local_mask.data() + size_t(ti) * gs.n_sel_aligned;
                const uint8_t bit = uint8_t(1u << ti);
                for (size_t j = 0; j < flags.size(); ++j) dst[j] = flags[j] & bit ? 0.0f : -1e9f;
            }
            continue;
        }
        for (uint32_t ti = 0; ti < gs.tok_count; ++ti) {
            float* mrow = gs.local_mask.data() + static_cast<size_t>(ti) * gs.n_sel_aligned;
            const auto& tc = tok_cells[ti];
            size_t u = 0;
            for (uint32_t cell : tc) {
                while (u < gs.cells.size() && gs.cells[u] < cell) ++u;
                if (u < gs.cells.size() && gs.cells[u] == cell) {
                    mrow[u] = 0.0f;
                }
            }
        }
    }
    return result;
}

void emit_qsa_indexed_gather_kv(MultiCoreCmdBuffer& cmd, const QsaSparseGatherKvConfig& cfg,
                               uint8_t index_tag, uint64_t index_offset) {
    const uint32_t width = cfg.head_dim;
    const uint32_t rows = cfg.dst_max_seq;
    if (!cfg.n_kv_heads || !width || width % 16 || width > UINT16_MAX ||
        !rows || !cfg.src_max_seq || index_offset % sizeof(uint32_t) ||
        std::max(cfg.src_max_seq, rows) > UINT32_MAX / width) {
        throw std::invalid_argument("invalid indexed KV gather shape");
    }
    // Split rows rather than heads so a two-head archive can use four cores.
    // Keep the index and result in device memory. No per-run command patches.
    for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
        const uint32_t first = uint64_t(rows) * c / cmd.num_cores();
        const uint32_t end = uint64_t(rows) * (c + 1u) / cmd.num_cores();
        if (first == end) continue;
        DmaGatherDesc d;
        d.src_data_format = DmaFormat::Bf16;
        d.fill_constant_en = 1;
        d.src_hstride = d.dst_hstride = d.src_wsize = d.dst_wsize = static_cast<uint16_t>(width);
        d.src_hsize = cfg.src_max_seq;
        d.dst_hsize = d.index_hsize = end - first;
        d.src_cstride = width * cfg.src_max_seq;
        d.dst_cstride = width * rows;
        d.index_cstride = end - first;
        d.index_addr = make_tagged_addr(index_tag, index_offset + first * sizeof(uint32_t));
        for (uint32_t h = 0; h < cfg.n_kv_heads; ++h) {
            const uint64_t src = uint64_t(h) * d.src_cstride * sizeof(uint16_t);
            const uint64_t dst = (uint64_t(h) * rows + first) * width * sizeof(uint16_t);
            d.src_addr = make_tagged_addr(cfg.tag_src_k, cfg.offset_src_k + src);
            d.dst_addr = make_tagged_addr(cfg.tag_dst_k, cfg.offset_dst_k + dst);
            cmd.core(c).emit_dma_gather(d);
            d.src_addr = make_tagged_addr(cfg.tag_src_v, cfg.offset_src_v + src);
            d.dst_addr = make_tagged_addr(cfg.tag_dst_v, cfg.offset_dst_v + dst);
            cmd.core(c).emit_dma_gather(d);
        }
    }
    if (cfg.emit_end_barrier) cmd.emit_all_cores_barrier(cfg.barrier_msg_id);
}

uint32_t emit_qsa_sparse_gather_kv_4core(MultiCoreCmdBuffer& cmd_buf, const QsaSparseGatherKvConfig& cfg) {
    if (cfg.n_kv_heads == 0 || cfg.head_dim == 0 || (cfg.head_dim % 16u) != 0 ||
        cfg.src_max_seq == 0 || cfg.dst_max_seq == 0) {
        throw std::invalid_argument("QsaSparseGatherKvConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t D = cfg.head_dim;
    const uint64_t src_head_stride = static_cast<uint64_t>(cfg.src_max_seq) * D * 2ULL;
    const uint64_t dst_head_stride = static_cast<uint64_t>(cfg.dst_max_seq) * D * 2ULL;

    uint32_t kv_start[kCoreNum], kv_len[kCoreNum];
    partition_units(cfg.n_kv_heads, num_cores, 1u, kv_start, kv_len);

    uint32_t b_copy = 64u;
    while (b_copy > 16u && 2u * lmem_tensor_bytes(b_copy, D, TiuPrec::Bf16) > kLaneSize) {
        b_copy /= 2u;
    }
    const uint32_t slot_sz = lmem_tensor_bytes(b_copy, D, TiuPrec::Bf16);
    const uint32_t buf_k = 0u;
    const uint32_t buf_v = align64(slot_sz);
    const uint32_t peak = buf_v + slot_sz;
    if (peak > kLaneSize) {
        throw std::runtime_error("emit_qsa_sparse_gather_kv_4core: LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (kv_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t kh = 0; kh < kv_len[c]; ++kh) {
            const uint32_t h = kv_start[c] + kh;
            const uint64_t sh = static_cast<uint64_t>(h) * src_head_stride;
            const uint64_t dh = static_cast<uint64_t>(h) * dst_head_stride;
            for (const auto& run : cfg.runs) {
                for (uint32_t off = 0; off < run.cell_len; off += b_copy) {
                    const uint32_t rows = std::min(b_copy, run.cell_len - off);
                    const uint64_t s_off = sh + static_cast<uint64_t>(run.cell_start + off) * D * 2ULL;
                    const uint64_t d_off = dh + static_cast<uint64_t>(run.dst_offset + off) * D * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(rows, D, D, DmaFormat::Bf16,
                                                   cfg.tag_src_k, cfg.offset_src_k + s_off, buf_k));
                    st.emit_dma_tensor(make_l2s_2d(rows, D, D, DmaFormat::Bf16,
                                                   buf_k, cfg.tag_dst_k, cfg.offset_dst_k + d_off));
                    st.emit_dma_tensor(make_s2l_2d(rows, D, D, DmaFormat::Bf16,
                                                   cfg.tag_src_v, cfg.offset_src_v + s_off, buf_v));
                    st.emit_dma_tensor(make_l2s_2d(rows, D, D, DmaFormat::Bf16,
                                                   buf_v, cfg.tag_dst_v, cfg.offset_dst_v + d_off));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak;
}

void qsa_indexer_score_ref_f32(const float* q_idx, const float* k_pool, const float* pool_mask,
                               uint32_t M, uint32_t n_pool, uint32_t idx_n_heads, uint32_t idx_head_dim,
                               float* out_scores) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(idx_head_dim));
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t p = 0; p < n_pool; ++p) {
            const float* krow = k_pool + static_cast<size_t>(p) * idx_head_dim;
            float score = 0.0f;
            for (uint32_t h = 0; h < idx_n_heads; ++h) {
                const float* qrow = q_idx + (static_cast<size_t>(m) * idx_n_heads + h) * idx_head_dim;
                double dot = 0.0;
                for (uint32_t d = 0; d < idx_head_dim; ++d) {
                    dot += static_cast<double>(qrow[d]) * krow[d];
                }
                if (dot > 0.0) score += static_cast<float>(dot) * scale;
            }
            float mval = pool_mask ? pool_mask[static_cast<size_t>(m) * n_pool + p] : 0.0f;
            out_scores[static_cast<size_t>(m) * n_pool + p] = score + mval;
        }
    }
}

// ============================================================================
// 3. PLE N-gram Hash Per-Layer Embeddings + Dilated Causal Conv1d Primitives
// ============================================================================

void ple_lookup_rows_to_bf16(const uint8_t* table_data,
                             GgmlType table_type,
                             uint64_t n_rows,
                             uint32_t ple_head_dim,
                             uint32_t ple_n_heads,
                             const int32_t* row_idxs,
                             uint32_t M,
                             float table_scale,
                             uint16_t* out_bf16) {
    if (!table_data || !row_idxs || !out_bf16 || M == 0 || ple_head_dim == 0 || ple_n_heads == 0) {
        throw std::invalid_argument("ple_lookup_rows_to_bf16: invalid arguments");
    }
    size_t blk_elems = 0, blk_bytes = 0;
    ggml_type_block_info(table_type, blk_elems, blk_bytes);
    if ((ple_head_dim % blk_elems) != 0) {
        throw std::invalid_argument("ple_lookup_rows_to_bf16: ple_head_dim not divisible by block size");
    }
    const size_t row_bytes = (static_cast<size_t>(ple_head_dim) / blk_elems) * blk_bytes;
    const size_t total_gathers = static_cast<size_t>(M) * ple_n_heads;

    for (size_t i = 0; i < total_gathers; ++i) {
        int32_t r = row_idxs[i];
        uint16_t* dst = out_bf16 + i * ple_head_dim;
        if (r < 0 || static_cast<uint64_t>(r) >= n_rows) {
            std::memset(dst, 0, static_cast<size_t>(ple_head_dim) * sizeof(uint16_t));
            continue;
        }
        const uint8_t* src = table_data + static_cast<uint64_t>(r) * row_bytes;
        dequantize_raw_to_bf16(src, ple_head_dim, table_type, dst, table_scale);
    }
}

uint32_t emit_ple_layer_4core(MultiCoreCmdBuffer& cmd_buf, const PleLayerConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 ||
        cfg.hc_mult < 2u || cfg.ple_emb_dim == 0 || (cfg.ple_emb_dim % 16u) != 0 ||
        cfg.conv_kernel < 2u || cfg.conv_dilation == 0 ||
        cfg.n_seqs == 0 || (cfg.M % cfg.n_seqs) != 0) {
        throw std::invalid_argument("PleLayerConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t hc = cfg.hc_mult;
    const uint32_t hc_dim = hc * H;
    const uint32_t K = cfg.conv_kernel;
    const uint32_t dil = cfg.conv_dilation;
    const uint32_t hist = (K - 1u) * dil;
    const uint32_t n_seq_tokens = cfg.M / cfg.n_seqs;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
    uint16_t msg = cfg.base_msg_id;
    uint32_t peak = 0u;

    // Step 1: key [M, hc * H] = ple_emb @ ple_key^T, value [M, H] = ple_emb @ ple_value^T
    if (cfg.kv_weights_are_bf16) {
        Bf16MatMulConfig mk;
        mk.M = cfg.M;
        mk.K = cfg.ple_emb_dim;
        mk.N = hc_dim;
        mk.tag_input = cfg.tag_act;
        mk.offset_input = cfg.offset_ple_emb;
        mk.tag_output = cfg.tag_act;
        mk.offset_output = cfg.offset_key;
        mk.tag_weight = cfg.tag_weights;
        mk.offset_weight = cfg.offset_w_key;
        mk.emit_barriers = false;
        peak = std::max(peak, emit_bf16_matmul_4core(cmd_buf, mk));

        Bf16MatMulConfig mv = mk;
        mv.N = H;
        mv.offset_output = cfg.offset_value;
        mv.offset_weight = cfg.offset_w_value;
        peak = std::max(peak, emit_bf16_matmul_4core(cmd_buf, mv));
    } else {
        Dq2MultiMatMulConfig mm;
        mm.M = cfg.M;
        mm.K = cfg.ple_emb_dim;
        mm.tag_input = cfg.tag_act;
        mm.offset_input = cfg.offset_ple_emb;
        mm.emit_barriers = false;

        Dq2MultiProjSpec pk;
        pk.N = hc_dim;
        pk.group_size = cfg.group_size;
        pk.weight_bits = cfg.key_bits;
        pk.sym_zp_bf16 = cfg.key_sym_zp;
        pk.tag_output = cfg.tag_act;
        pk.offset_output = cfg.offset_key;
        pk.tag_weight = cfg.tag_weights;
        pk.tag_scale_zp = cfg.tag_weights;
        pk.offset_weight = cfg.offset_w_key;
        pk.offset_scale_zp = cfg.offset_q_key;
        mm.projs.push_back(pk);

        Dq2MultiProjSpec pv;
        pv.N = H;
        pv.group_size = cfg.group_size;
        pv.weight_bits = cfg.val_bits;
        pv.sym_zp_bf16 = cfg.val_sym_zp;
        pv.tag_output = cfg.tag_act;
        pv.offset_output = cfg.offset_value;
        pv.tag_weight = cfg.tag_weights;
        pv.tag_scale_zp = cfg.tag_weights;
        pv.offset_weight = cfg.offset_w_value;
        pv.offset_scale_zp = cfg.offset_q_value;
        mm.projs.push_back(pv);

        peak = std::max(peak, emit_dq2_multi_matmul_4core(cmd_buf, mm));
    }
    cmd_buf.emit_all_cores_barrier(next_msg_id(msg));

    // Step 2: Per-stream fused Grouped RMSNorm + Signed-Sqrt Gate + Dilated Causal Conv1d + SiLU + Add
    // Partition streams s in [0, hc) across active cores (1 stream/core on 4 cores -> zero cross-core sync!)
    uint32_t s_start[kCoreNum], s_len[kCoreNum];
    partition_units(hc, num_cores, 1u, s_start, s_len);

    // Helper: signed-sqrt-sigmoid gate on scalar column [tm, 1] FP32
    auto emit_ple_gate_col = [&](CoreCmdStream& st, uint32_t tm,
                                 uint32_t s_col, uint32_t gate_col,
                                 uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t c4) {
        // abs_s = max(|s|, 1e-6); mag = abs_s * rsqrt(abs_s) = sqrt(abs_s)
        emit_ar_unary(st, ArEuType::Abs, TiuPrec::Fp32, tm, 1u, c0, s_col);
        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, 1u, c0, c0, f32_bits(1e-6f));
        emit_rsqrt_fp32(st, tm, 1u, c1, c0);
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, c0, c0, c1); // c0 = mag

        // sgn(s) = clamp(clamp(s * 1e18, -1, 1) * 1e18, -1, 1) (exact for |s| >= 1e-36, 0 for 0)
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, c1, s_col, f32_bits(1e18f));
        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, 1u, c1, c1, f32_bits(-1.0f));
        emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tm, 1u, c1, c1, f32_bits(1.0f));
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, c1, c1, f32_bits(1e18f));
        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, 1u, c1, c1, f32_bits(-1.0f));
        emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tm, 1u, c1, c1, f32_bits(1.0f));

        // gate = sigmoid(sgn(s) * mag)
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, c4, c1, c0);
        emit_lmem_fp32_sigmoid(st, tm, 1u, c4, gate_col, c0, c1, c2, c3);
    };

    if (n_seq_tokens == 1u) {
        // Fast Decode / Batched-Decode (1 token per sequence): fused single-pass conv state update + conv1d + silu + add!
        uint32_t cur = 0u;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t bsz = lmem_tensor_bytes(1u, H, TiuPrec::Bf16);
        const uint32_t fsz = lmem_tensor_bytes(1u, H, TiuPrec::Fp32);
        const uint32_t wbc = lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32);
        const uint32_t csz = lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32);

        const uint32_t key_bf   = alloc(bsz);
        const uint32_t val_bf   = alloc(bsz);
        const uint32_t res_bf   = alloc(bsz);
        const uint32_t key_f    = alloc(fsz);
        const uint32_t qry_f    = alloc(fsz);
        const uint32_t res_f    = alloc(fsz);
        const uint32_t gated_f  = alloc(fsz);
        const uint32_t normg_f  = alloc(fsz);
        const uint32_t conv_acc = alloc(fsz);
        const uint32_t tmp_f    = alloc(fsz);
        const uint32_t sig_f    = alloc(fsz);
        const uint32_t t0       = alloc(fsz), t1 = alloc(fsz), t2 = alloc(fsz), t3 = alloc(fsz);
        const uint32_t st_row_f = alloc(fsz);
        const uint32_t wn_tmp   = alloc(fsz);
        const uint32_t wnk_bc   = alloc(wbc);
        const uint32_t wnq_bc   = alloc(wbc);
        const uint32_t wnc_bc   = alloc(wbc);
        std::vector<uint32_t> cw_bc(K);
        for (uint32_t k = 0; k < K; ++k) cw_bc[k] = alloc(wbc);
        const uint32_t red      = alloc(csz);
        const uint32_t gate_col = alloc(csz);
        const uint32_t c0       = alloc(csz), c1 = alloc(csz), c2 = alloc(csz), c3 = alloc(csz), c4 = alloc(csz);
        peak = std::max(peak, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("emit_ple_layer_4core (decode): LMEM overflow (" + std::to_string(cur) + "B)");
        }

        for (uint32_t c = 0; c < num_cores; ++c) {
            if (s_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            for (uint32_t si = 0; si < s_len[c]; ++si) {
                const uint32_t s = s_start[c] + si;
                const uint64_t norm_off = static_cast<uint64_t>(s) * H * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_norm_key + norm_off, wn_tmp));
                emit_lane_bcast(st, TiuPrec::Fp32, H, wnk_bc, wn_tmp);
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_norm_query + norm_off, wn_tmp));
                emit_lane_bcast(st, TiuPrec::Fp32, H, wnq_bc, wn_tmp);
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_norm_conv + norm_off, wn_tmp));
                emit_lane_bcast(st, TiuPrec::Fp32, H, wnc_bc, wn_tmp);
                for (uint32_t k = 0; k < K; ++k) {
                    const uint64_t cwo = cfg.offset_conv_w +
                        (static_cast<uint64_t>(k) * hc_dim + static_cast<uint64_t>(s) * H) * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(1u, H, hc_dim, DmaFormat::Fp32, cfg.tag_conv_w, cwo, wn_tmp));
                    emit_lane_bcast(st, TiuPrec::Fp32, H, cw_bc[k], wn_tmp);
                }

                for (uint32_t seq = 0; seq < cfg.n_seqs; ++seq) {
                    const uint64_t hc_off = (static_cast<uint64_t>(seq) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;
                    const uint64_t v_off  = static_cast<uint64_t>(seq) * H * 2ULL;

                    st.emit_dma_tensor(make_s2l_2d(1u, H, hc_dim, DmaFormat::Bf16, cfg.tag_act, cfg.offset_key + hc_off, key_bf));
                    st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_value + v_off, val_bf));
                    st.emit_dma_tensor(make_s2l_2d(1u, H, hc_dim, DmaFormat::Bf16, cfg.tag_act, cfg.offset_res_hc + hc_off, res_bf));

                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, key_f, key_bf);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, res_f, res_bf);
                    emit_ar_unary(st, ArEuType::Copy, TiuPrec::Fp32, 1u, H, qry_f, res_f);

                    emit_lmem_rmsnorm_fp32(st, 1u, H, cfg.rms_eps, key_f, wnk_bc, red);
                    emit_lmem_rmsnorm_fp32(st, 1u, H, cfg.rms_eps, qry_f, wnq_bc, red);

                    // s_dot = (1 / sqrt(H)) * sum(key_f * qry_f)
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, H, tmp_f, key_f, qry_f);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, H, red, tmp_f);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, red, red, f32_bits(inv_sqrt_h));
                    emit_ple_gate_col(st, 1u, red, gate_col, c0, c1, c2, c3, c4);

                    // gated = value * gate
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, gated_f, val_bf);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, 1u, H, gated_f, gated_f, gate_col);

                    // norm_g = rmsnorm(gated, norm_conv)
                    emit_ar_unary(st, ArEuType::Copy, TiuPrec::Fp32, 1u, H, normg_f, gated_f);
                    emit_lmem_rmsnorm_fp32(st, 1u, H, cfg.rms_eps, normg_f, wnc_bc, red);

                    // Dilated causal conv1d: taps at state[k * dil] for k = 0..K-2, and norm_g for k = K-1
                    const uint64_t slot_base = cfg.offset_conv_state +
                                               static_cast<uint64_t>(seq) * cfg.conv_state_slot_stride;
                    auto state_row_off = [&](uint32_t r) -> uint64_t {
                        return slot_base + (static_cast<uint64_t>(r) * hc_dim + static_cast<uint64_t>(s) * H) * 4ULL;
                    };

                    // Current tap k = K-1
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, 1u, H, conv_acc, normg_f, cw_bc[K - 1u]);
                    // Historical taps k = 0..K-2
                    for (uint32_t k = 0; k + 1u < K; ++k) {
                        st.emit_dma_tensor(make_s2l_2d(1u, H, hc_dim, DmaFormat::Fp32,
                                                       cfg.tag_conv_state, state_row_off(k * dil), st_row_f));
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, 1u, H, tmp_f, st_row_f, cw_bc[k]);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, H, conv_acc, conv_acc, tmp_f);
                    }

                    // Shift conv_state[1..hist-1] -> [0..hist-2] and write normg_f -> [hist-1]
                    for (uint32_t r = 1u; r < hist; ++r) {
                        st.emit_dma_tensor(make_s2l_2d(1u, H, hc_dim, DmaFormat::Fp32,
                                                       cfg.tag_conv_state, state_row_off(r), st_row_f));
                        st.emit_dma_tensor(make_l2s_2d(1u, H, hc_dim, DmaFormat::Fp32,
                                                       st_row_f, cfg.tag_conv_state, state_row_off(r - 1u)));
                    }
                    st.emit_dma_tensor(make_l2s_2d(1u, H, hc_dim, DmaFormat::Fp32,
                                                   normg_f, cfg.tag_conv_state, state_row_off(hist - 1u)));

                    // conv_out = silu(conv_acc); res_out = res_in + gated + conv_out
                    emit_lmem_fp32_sigmoid(st, 1u, H, conv_acc, sig_f, t0, t1, t2, t3);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, H, conv_acc, conv_acc, sig_f);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, H, res_f, res_f, gated_f);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, H, res_f, res_f, conv_acc);

                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, H, res_bf, res_f);
                    st.emit_dma_tensor(make_l2s_2d(1u, H, hc_dim, DmaFormat::Bf16,
                                                   res_bf, cfg.tag_act, cfg.offset_res_hc + hc_off));
                }
            }
        }
    } else {
        // Prefill / Multi-token path (n_seq_tokens > 1):
        //   Sub-step A: compute gated (overwrites offset_key) and norm_g (written into offset_conv_buf[seq, hist..hist+T])
        //               and update persistent ple_conv_state[seq, 0..hist-1].
        //   Sub-step B: dilated causal depthwise conv1d + SiLU + res_hc + gated -> res_hc.
        const uint32_t padded_t = hist + n_seq_tokens;

        // Sub-step A
        {
            uint32_t tm_cap = std::min<uint32_t>(n_seq_tokens, 32u);
            auto calc_a = [&](uint32_t tm) -> uint32_t {
                return 3u * lmem_tensor_bytes(tm, H, TiuPrec::Bf16) +
                       3u * lmem_tensor_bytes(tm, H, TiuPrec::Fp32) +
                       lmem_tensor_bytes(1u, H, TiuPrec::Fp32) +
                       3u * lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32) +
                       7u * lmem_tensor_bytes(tm, 1u, TiuPrec::Fp32);
            };
            while (tm_cap > 16u && calc_a(tm_cap) > kLaneSize) {
                tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
            }
            uint32_t cur = 0u;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t bsz = lmem_tensor_bytes(tm_cap, H, TiuPrec::Bf16);
            const uint32_t fsz = lmem_tensor_bytes(tm_cap, H, TiuPrec::Fp32);
            const uint32_t wbc = lmem_tensor_bytes(kNpuNum, H, TiuPrec::Fp32);
            const uint32_t csz = lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32);

            const uint32_t key_bf  = alloc(bsz);
            const uint32_t val_bf  = alloc(bsz);
            const uint32_t res_bf  = alloc(bsz);
            const uint32_t key_f   = alloc(fsz);
            const uint32_t qry_f   = alloc(fsz);
            const uint32_t tmp_f   = alloc(fsz);
            const uint32_t wn_tmp  = alloc(lmem_tensor_bytes(1u, H, TiuPrec::Fp32));
            const uint32_t wnk_bc  = alloc(wbc);
            const uint32_t wnq_bc  = alloc(wbc);
            const uint32_t wnc_bc  = alloc(wbc);
            const uint32_t red     = alloc(csz);
            const uint32_t gate_c  = alloc(csz);
            const uint32_t c0      = alloc(csz), c1 = alloc(csz), c2 = alloc(csz), c3 = alloc(csz), c4 = alloc(csz);
            peak = std::max(peak, cur);
            if (cur > kLaneSize) {
                throw std::runtime_error("emit_ple_layer_4core (prefill A): LMEM overflow");
            }

            for (uint32_t c = 0; c < num_cores; ++c) {
                if (s_len[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                for (uint32_t si = 0; si < s_len[c]; ++si) {
                    const uint32_t s = s_start[c] + si;
                    const uint64_t norm_off = static_cast<uint64_t>(s) * H * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_norm_key + norm_off, wn_tmp));
                    emit_lane_bcast(st, TiuPrec::Fp32, H, wnk_bc, wn_tmp);
                    st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_norm_query + norm_off, wn_tmp));
                    emit_lane_bcast(st, TiuPrec::Fp32, H, wnq_bc, wn_tmp);
                    st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_norm_conv + norm_off, wn_tmp));
                    emit_lane_bcast(st, TiuPrec::Fp32, H, wnc_bc, wn_tmp);

                    for (uint32_t seq = 0; seq < cfg.n_seqs; ++seq) {
                        const uint64_t slot_base = cfg.offset_conv_state +
                                                   static_cast<uint64_t>(seq) * cfg.conv_state_slot_stride;
                        const uint64_t cbuf_seq_base = cfg.offset_conv_buf +
                                                       static_cast<uint64_t>(seq) * padded_t * hc_dim * 2ULL;

                        // Copy hist rows from persistent FP32 state -> BF16 conv_buf[0..hist-1]
                        for (uint32_t r = 0; r < hist; ++r) {
                            const uint64_t st_off = slot_base + (static_cast<uint64_t>(r) * hc_dim + static_cast<uint64_t>(s) * H) * 4ULL;
                            const uint64_t cb_off = cbuf_seq_base + (static_cast<uint64_t>(r) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(1u, H, hc_dim, DmaFormat::Fp32, cfg.tag_conv_state, st_off, key_f));
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, H, key_bf, key_f);
                            st.emit_dma_tensor(make_l2s_2d(1u, H, hc_dim, DmaFormat::Bf16, key_bf, cfg.tag_act, cb_off));
                        }

                        // Compute gated (stored in offset_key) and norm_g (stored in conv_buf[hist..hist+T-1])
                        for (uint32_t t_off = 0; t_off < n_seq_tokens; t_off += tm_cap) {
                            const uint32_t tm = std::min(tm_cap, n_seq_tokens - t_off);
                            const uint32_t m0 = seq * n_seq_tokens + t_off;
                            const uint64_t hc_off = (static_cast<uint64_t>(m0) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;
                            const uint64_t v_off  = static_cast<uint64_t>(m0) * H * 2ULL;
                            const uint64_t cb_off = cbuf_seq_base +
                                (static_cast<uint64_t>(hist + t_off) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;

                            st.emit_dma_tensor(make_s2l_2d(tm, H, hc_dim, DmaFormat::Bf16, cfg.tag_act, cfg.offset_key + hc_off, key_bf));
                            st.emit_dma_tensor(make_s2l_2d(tm, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_value + v_off, val_bf));
                            st.emit_dma_tensor(make_s2l_2d(tm, H, hc_dim, DmaFormat::Bf16, cfg.tag_act, cfg.offset_res_hc + hc_off, res_bf));

                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, key_f, key_bf);
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, qry_f, res_bf);
                            emit_lmem_rmsnorm_fp32(st, tm, H, cfg.rms_eps, key_f, wnk_bc, red);
                            emit_lmem_rmsnorm_fp32(st, tm, H, cfg.rms_eps, qry_f, wnq_bc, red);

                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f, key_f, qry_f);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, H, red, tmp_f);
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(inv_sqrt_h));
                            emit_ple_gate_col(st, tm, red, gate_c, c0, c1, c2, c3, c4);

                            // gated -> key_f, store to offset_key
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, key_f, val_bf);
                            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, key_f, key_f, gate_c);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, key_bf, key_f);
                            st.emit_dma_tensor(make_l2s_2d(tm, H, hc_dim, DmaFormat::Bf16, key_bf, cfg.tag_act, cfg.offset_key + hc_off));

                            // norm_g = rmsnorm(gated, norm_conv) -> conv_buf[hist + t_off]
                            emit_lmem_rmsnorm_fp32(st, tm, H, cfg.rms_eps, key_f, wnc_bc, red);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, key_bf, key_f);
                            st.emit_dma_tensor(make_l2s_2d(tm, H, hc_dim, DmaFormat::Bf16, key_bf, cfg.tag_act, cb_off));
                        }

                        // Save last `hist` rows of conv_buf [n_seq_tokens .. n_seq_tokens+hist-1] -> persistent FP32 state
                        for (uint32_t r = 0; r < hist; ++r) {
                            const uint64_t cb_off = cbuf_seq_base +
                                (static_cast<uint64_t>(n_seq_tokens + r) * hc_dim + static_cast<uint64_t>(s) * H) * 2ULL;
                            const uint64_t st_off = slot_base + (static_cast<uint64_t>(r) * hc_dim + static_cast<uint64_t>(s) * H) * 4ULL;
                            st.emit_dma_tensor(make_s2l_2d(1u, H, hc_dim, DmaFormat::Bf16, cfg.tag_act, cb_off, key_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, key_f, key_bf);
                            st.emit_dma_tensor(make_l2s_2d(1u, H, hc_dim, DmaFormat::Fp32, key_f, cfg.tag_conv_state, st_off));
                        }
                    }
                }
            }
        }

        // Sub-step B: dilated causal depthwise conv1d + SiLU + res_hc + gated -> res_hc (channel-tiled per stream)
        {
            const uint32_t tw_cap = std::min<uint32_t>(H, 512u);
            uint32_t tm_cap = std::min<uint32_t>(n_seq_tokens, 64u);
            auto calc_b = [&](uint32_t tm) -> uint32_t {
                return lmem_tensor_bytes(tm, tw_cap, TiuPrec::Bf16) +
                       7u * lmem_tensor_bytes(tm, tw_cap, TiuPrec::Fp32) +
                       lmem_tensor_bytes(1u, tw_cap, TiuPrec::Fp32) +
                       K * lmem_tensor_bytes(kNpuNum, tw_cap, TiuPrec::Fp32);
            };
            while (tm_cap > 16u && calc_b(tm_cap) > kLaneSize) {
                tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
            }
            uint32_t cur = 0u;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t bsz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Bf16);
            const uint32_t fsz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32);
            const uint32_t x_bf  = alloc(bsz);
            const uint32_t acc_f = alloc(fsz);
            const uint32_t x_f   = alloc(fsz);
            const uint32_t sig_f = alloc(fsz);
            const uint32_t t0    = alloc(fsz), t1 = alloc(fsz), t2 = alloc(fsz), t3 = alloc(fsz);
            const uint32_t w0    = alloc(lmem_tensor_bytes(1u, tw_cap, TiuPrec::Fp32));
            std::vector<uint32_t> w_bc(K);
            for (uint32_t k = 0; k < K; ++k) w_bc[k] = alloc(lmem_tensor_bytes(kNpuNum, tw_cap, TiuPrec::Fp32));
            peak = std::max(peak, cur);
            if (cur > kLaneSize) {
                throw std::runtime_error("emit_ple_layer_4core (prefill B): LMEM overflow");
            }

            for (uint32_t c = 0; c < num_cores; ++c) {
                if (s_len[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                for (uint32_t si = 0; si < s_len[c]; ++si) {
                    const uint32_t s = s_start[c] + si;
                    for (uint32_t local_h = 0; local_h < H; local_h += tw_cap) {
                        const uint32_t tw = std::min(tw_cap, H - local_h);
                        const uint32_t ch = s * H + local_h;
                        for (uint32_t k = 0; k < K; ++k) {
                            const uint64_t cwo = cfg.offset_conv_w +
                                (static_cast<uint64_t>(k) * hc_dim + ch) * 4ULL;
                            st.emit_dma_tensor(make_s2l_2d(1u, tw, hc_dim, DmaFormat::Fp32, cfg.tag_conv_w, cwo, w0));
                            emit_lane_bcast(st, TiuPrec::Fp32, tw, w_bc[k], w0);
                        }
                        for (uint32_t seq = 0; seq < cfg.n_seqs; ++seq) {
                            const uint64_t cbuf_seq_base = cfg.offset_conv_buf +
                                static_cast<uint64_t>(seq) * padded_t * hc_dim * 2ULL;
                            for (uint32_t t_off = 0; t_off < n_seq_tokens; t_off += tm_cap) {
                                const uint32_t tm = std::min(tm_cap, n_seq_tokens - t_off);
                                for (uint32_t k = 0; k < K; ++k) {
                                    const uint64_t tap_off = cbuf_seq_base +
                                        (static_cast<uint64_t>(t_off + k * dil) * hc_dim + ch) * 2ULL;
                                    st.emit_dma_tensor(make_s2l_2d(tm, tw, hc_dim, DmaFormat::Bf16,
                                                                   cfg.tag_act, tap_off, x_bf));
                                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, x_f, x_bf);
                                    if (k == 0u) {
                                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, acc_f, x_f, w_bc[k]);
                                    } else {
                                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, x_f, x_f, w_bc[k]);
                                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, acc_f, acc_f, x_f);
                                    }
                                }
                                // SiLU(conv_raw)
                                emit_lmem_fp32_sigmoid(st, tm, tw, acc_f, sig_f, t0, t1, t2, t3);
                                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, acc_f, acc_f, sig_f);

                                // + gated (stored in offset_key) + res_hc
                                const uint32_t m0 = seq * n_seq_tokens + t_off;
                                const uint64_t hc_off = (static_cast<uint64_t>(m0) * hc_dim + ch) * 2ULL;
                                st.emit_dma_tensor(make_s2l_2d(tm, tw, hc_dim, DmaFormat::Bf16,
                                                               cfg.tag_act, cfg.offset_key + hc_off, x_bf));
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, x_f, x_bf);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, acc_f, acc_f, x_f);

                                st.emit_dma_tensor(make_s2l_2d(tm, tw, hc_dim, DmaFormat::Bf16,
                                                               cfg.tag_act, cfg.offset_res_hc + hc_off, x_bf));
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, x_f, x_bf);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, acc_f, acc_f, x_f);

                                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, x_bf, acc_f);
                                st.emit_dma_tensor(make_l2s_2d(tm, tw, hc_dim, DmaFormat::Bf16,
                                                               x_bf, cfg.tag_act, cfg.offset_res_hc + hc_off));
                            }
                        }
                    }
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg_id(msg));
    }
    return peak;
}

void ple_layer_ref_f32(const float* ple_emb,
                       const float* res_hc_in,
                       const float* w_key,
                       const float* w_value,
                       const float* norm_key,
                       const float* norm_query,
                       const float* norm_conv,
                       const float* conv_w,
                       float* conv_state,
                       uint32_t M,
                       uint32_t n_seqs,
                       uint32_t hidden,
                       uint32_t hc,
                       uint32_t ple_emb_dim,
                       uint32_t conv_kernel,
                       uint32_t conv_dilation,
                       float rms_eps,
                       float* res_hc_out) {
    const uint32_t hc_dim = hc * hidden;
    const uint32_t hist = (conv_kernel - 1u) * conv_dilation;
    const uint32_t n_seq_tokens = M / n_seqs;
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden));

    auto grouped_rmsnorm = [&](const float* in, const float* w, float* out) {
        for (uint32_t s = 0; s < hc; ++s) {
            const float* xs = in + static_cast<size_t>(s) * hidden;
            const float* ws = w + static_cast<size_t>(s) * hidden;
            float* os = out + static_cast<size_t>(s) * hidden;
            double ss = 0.0;
            for (uint32_t d = 0; d < hidden; ++d) ss += static_cast<double>(xs[d]) * xs[d];
            float ir = 1.0f / std::sqrt(static_cast<float>(ss / hidden) + rms_eps);
            for (uint32_t d = 0; d < hidden; ++d) os[d] = xs[d] * ir * ws[d];
        }
    };

    std::vector<float> key(static_cast<size_t>(M) * hc_dim, 0.0f);
    std::vector<float> val(static_cast<size_t>(M) * hidden, 0.0f);
    std::vector<float> gated(static_cast<size_t>(M) * hc_dim, 0.0f);
    std::vector<float> normg(static_cast<size_t>(M) * hc_dim, 0.0f);

    for (uint32_t m = 0; m < M; ++m) {
        const float* erow = ple_emb + static_cast<size_t>(m) * ple_emb_dim;
        for (uint32_t o = 0; o < hc_dim; ++o) {
            const float* wrow = w_key + static_cast<size_t>(o) * ple_emb_dim;
            double acc = 0.0;
            for (uint32_t k = 0; k < ple_emb_dim; ++k) acc += static_cast<double>(erow[k]) * wrow[k];
            key[static_cast<size_t>(m) * hc_dim + o] = static_cast<float>(acc);
        }
        for (uint32_t o = 0; o < hidden; ++o) {
            const float* wrow = w_value + static_cast<size_t>(o) * ple_emb_dim;
            double acc = 0.0;
            for (uint32_t k = 0; k < ple_emb_dim; ++k) acc += static_cast<double>(erow[k]) * wrow[k];
            val[static_cast<size_t>(m) * hidden + o] = static_cast<float>(acc);
        }

        std::vector<float> kn(hc_dim), qn(hc_dim);
        grouped_rmsnorm(key.data() + static_cast<size_t>(m) * hc_dim, norm_key, kn.data());
        grouped_rmsnorm(res_hc_in + static_cast<size_t>(m) * hc_dim, norm_query, qn.data());

        float* grow = gated.data() + static_cast<size_t>(m) * hc_dim;
        const float* vrow = val.data() + static_cast<size_t>(m) * hidden;
        for (uint32_t s = 0; s < hc; ++s) {
            double dot = 0.0;
            for (uint32_t d = 0; d < hidden; ++d) {
                dot += static_cast<double>(kn[s * hidden + d]) * qn[s * hidden + d];
            }
            float sv = static_cast<float>(dot) * inv_sqrt_h;
            float mag = std::sqrt(std::max(std::fabs(sv), 1e-6f));
            float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
            float g = 1.0f / (1.0f + std::exp(-(sgn * mag)));
            for (uint32_t d = 0; d < hidden; ++d) {
                grow[s * hidden + d] = vrow[d] * g;
            }
        }
        grouped_rmsnorm(grow, norm_conv, normg.data() + static_cast<size_t>(m) * hc_dim);
    }

    for (uint32_t seq = 0; seq < n_seqs; ++seq) {
        float* st_seq = conv_state + static_cast<size_t>(seq) * hist * hc_dim;
        std::vector<float> padded(static_cast<size_t>(hist + n_seq_tokens) * hc_dim, 0.0f);
        std::memcpy(padded.data(), st_seq, static_cast<size_t>(hist) * hc_dim * sizeof(float));
        std::memcpy(padded.data() + static_cast<size_t>(hist) * hc_dim,
                    normg.data() + static_cast<size_t>(seq) * n_seq_tokens * hc_dim,
                    static_cast<size_t>(n_seq_tokens) * hc_dim * sizeof(float));

        // Update state with last `hist` rows
        std::memcpy(st_seq, padded.data() + static_cast<size_t>(n_seq_tokens) * hc_dim,
                    static_cast<size_t>(hist) * hc_dim * sizeof(float));

        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t m = seq * n_seq_tokens + t;
            const float* rin = res_hc_in + static_cast<size_t>(m) * hc_dim;
            const float* gr  = gated.data() + static_cast<size_t>(m) * hc_dim;
            float* rout      = res_hc_out + static_cast<size_t>(m) * hc_dim;
            for (uint32_t ch = 0; ch < hc_dim; ++ch) {
                double acc = 0.0;
                for (uint32_t k = 0; k < conv_kernel; ++k) {
                    acc += static_cast<double>(conv_w[static_cast<size_t>(k) * hc_dim + ch]) *
                           padded[static_cast<size_t>(t + k * conv_dilation) * hc_dim + ch];
                }
                float cv = static_cast<float>(acc);
                float co = cv / (1.0f + std::exp(-cv));
                rout[ch] = rin[ch] + gr[ch] + co;
            }
        }
    }
}

} // namespace cv84x6
