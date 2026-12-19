#include "cv84x6/jit_ops.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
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

void emit_ar_bin(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                 uint32_t c, uint32_t w,
                 uint32_t dst, uint32_t s0, uint32_t s1) {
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

void emit_ar_const(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                   uint32_t c, uint32_t w,
                   uint32_t dst, uint32_t s0, uint32_t imm) {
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

void emit_ar_cast(CoreCmdStream& st, TiuPrec dst_p, TiuPrec src_p,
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

// Broadcast opd1 [1, c, 1, 1] along W onto opd0 [1, c, 1, w]
void emit_ar_bcast_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t s0, uint32_t s1_col) {
    uint32_t eu = prec_eu_elems(prec);
    uint32_t slices = div_up(c, kNpuNum);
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

// Broadcast opd1 [1, 16, 1, w] (already lane-broadcasted across lanes 0..15) across all C slices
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

// Broadcast opd1 [1, 16, 1, 1] (lane-broadcasted scalar) across all C and W
void emit_ar_bcast_cw(CoreCmdStream& st, ArEuType op, TiuPrec prec,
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

// Outer product: dst[c, w] = col[c, 1] * row_bc[16, w]
void emit_ar_outer_mul(CoreCmdStream& st, TiuPrec prec,
                       uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t col_c1, uint32_t row_1w_bc) {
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

// Lane broadcast [1, 1, 1, w] -> [1, 16, 1, w]
void emit_lane_bcast(CoreCmdStream& st, TiuPrec prec, uint32_t w,
                     uint32_t dst_bc, uint32_t src_lane0) {
    CwBcDesc bc;
    bc.tsk_eu_typ = CwBcEuType::LBc;
    bc.opt_res0_prec = prec;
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

void emit_reduce_w(CoreCmdStream& st, ReduceEuType op, TiuPrec prec,
                   uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ReduceDesc r;
    r.tsk_eu_typ = op;
    r.opt_res0_prec = prec;
    r.opt_opd0_prec = prec;
    r.res0_c = static_cast<uint16_t>(c);
    r.res0_w = 1;
    r.opd0_c = static_cast<uint16_t>(c);
    r.opd0_w = static_cast<uint16_t>(w);
    r.res0_addr = dst;
    r.opd0_addr = src;
    st.emit_reduce(r);
}

void emit_rsqrt_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t src) {
    SfuDesc s;
    s.tsk_eu_typ = SfuEuType::Rsqrt;
    s.opt_res0_prec = TiuPrec::Fp32;
    s.opt_opd0_prec = TiuPrec::Fp32;
    s.opd2_n_str = 2; // 3 Newton-Raphson iterations (~6 digits exact)
    s.res0_c = static_cast<uint16_t>(c);
    s.res0_w = static_cast<uint16_t>(w);
    s.res0_addr = dst;
    s.opd0_addr = src;
    st.emit_sfu(s);
}

// Compute 1 / y for strictly positive FP32 y using rsqrt(y)^2 (~6 digits exact)
void emit_rcp_pos_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t src) {
    emit_rsqrt_fp32(st, c, w, dst, src);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, dst, dst, dst);
}

// In-LMEM RMSNorm on x_f32 [1, c, 1, w] using gamma_bc [1, 16, 1, w] (already lane-broadcasted)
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

Mm2Desc make_mm2(Mm2EuType eu, uint32_t res_c, uint32_t res_w,
                 uint32_t opd1_c, uint32_t opd1_w,
                 uint32_t opd0_addr, uint32_t opd1_addr, uint32_t res0_addr) {
    Mm2Desc m;
    m.tsk_eu_typ = eu;
    m.opt_opd0_prec = TiuPrec::Bf16;
    m.opt_opd1_prec = TiuPrec::Bf16;
    m.opt_res0_prec = TiuPrec::Bf16;
    m.opt_opd2_prec = TiuPrec::Fp32;
    m.opt_opd0_sign = 1;
    m.opt_opd1_sign = 1;
    m.opt_res0_sign = 1;
    m.opt_opd2_const = 1;
    m.opt_opd5_const = 1;
    m.opt_res_add = 0;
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

void emit_lmem_fp32_exp(CoreCmdStream& st, uint32_t c, uint32_t w,
                        uint32_t x_addr, uint32_t out_addr,
                        uint32_t tmp0, uint32_t tmp1, uint32_t tmp2) {
    // Clamp x to [-87.0, 87.0] -> guarantees k in [-126, 126], 0 NaN/Inf
    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c, w, tmp0, x_addr, f32_bits(-87.0f));
    emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, c, w, tmp0, tmp0, f32_bits(87.0f));

    // k = round(x * log2(e))
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp0,
                  f32_bits(1.4426950408889634f));
    emit_ar_cast(st, TiuPrec::Int32, TiuPrec::Fp32, c, w, tmp2, tmp1);
    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Int32, c, w, tmp1, tmp2);

    // r = x - float(k) * ln(2), |r| <= ln(2)/2 = 0.3466
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1,
                  f32_bits(0.6931471805599453f));
    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, c, w, tmp0, tmp0, tmp1);

    // 2^k = reinterpret_f32((k + 127) << 23)
    emit_ar_const(st, ArEuType::Add, TiuPrec::Int32, c, w, tmp2, tmp2, 127u);
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::LogicShift;
        a.tsk_opd_num = 2;
        a.opt_opd1_const = 1;
        a.opt_res0_prec = TiuPrec::Int32;
        a.opt_opd0_prec = TiuPrec::Int32;
        a.opt_opd1_prec = TiuPrec::Int8;
        a.opt_opd1_sign = 1;
        a.res0_c = static_cast<uint16_t>(c);
        a.res0_w = static_cast<uint16_t>(w);
        a.res0_addr = tmp2;
        a.opd0_addr = tmp2;
        a.opd1_addr = 23u;
        st.emit_ar(a);
    }

    // Degree-5 Horner polynomial for exp(r) on [-0.3466, +0.3466]
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp0, f32_bits(1.0f / 120.0f));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f / 24.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f / 6.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(0.5f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp1, tmp1, tmp0);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp1, tmp1, f32_bits(1.0f));

    // out = exp(r) * 2^k
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_addr, tmp1, tmp2);
}

void emit_lmem_fp32_sigmoid(CoreCmdStream& st, uint32_t c, uint32_t w,
                            uint32_t x_addr, uint32_t out_addr,
                            uint32_t tmp0, uint32_t tmp1, uint32_t tmp2, uint32_t tmp3) {
    // sigmoid(x) = 1 / (1 + exp(-x))
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, tmp3, x_addr, f32_bits(-1.0f));
    emit_lmem_fp32_exp(st, c, w, tmp3, tmp3, tmp0, tmp1, tmp2);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, w, tmp3, tmp3, f32_bits(1.0f));
    emit_rcp_pos_fp32(st, c, w, out_addr, tmp3);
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

// ============================================================================
// 4-Core RMSNorm
// ============================================================================

uint32_t emit_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf, const RmsNormConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16) != 0) {
        throw std::invalid_argument("RmsNormConfig: M > 0 and hidden must be multiple of 16");
    }

    // Partition M rows across 4 cores
    uint32_t m_start[kCoreNum] = {0, 0, 0, 0};
    uint32_t m_len[kCoreNum] = {0, 0, 0, 0};
    {
        uint32_t base = cfg.M / kCoreNum;
        uint32_t rem = cfg.M % kCoreNum;
        uint32_t pos = 0;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            m_start[c] = pos;
            m_len[c] = base + (c < rem ? 1u : 0u);
            pos += m_len[c];
        }
    }

    // Choose row tile tm so LMEM easily fits <= 256 KiB/lane
    uint32_t max_m = *std::max_element(m_len, m_len + kCoreNum);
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

    for (uint32_t c = 0; c < kCoreNum; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        // Load F32 gamma [1, 1, 1, hidden] and lane-broadcast to all 16 lanes
        st.emit_dma_tensor(
            make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                        cfg.tag_weight, cfg.offset_weight, g0_addr),
            cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
        emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, gbc_addr, g0_addr);

        for (uint32_t local_m = 0; local_m < m_len[c]; local_m += tm_cap) {
            uint32_t tm = std::min(tm_cap, m_len[c] - local_m);
            uint64_t row_off_bytes = static_cast<uint64_t>(m_start[c] + local_m) * cfg.hidden * 2ULL;

            st.emit_dma_tensor(
                make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                            cfg.tag_input, cfg.offset_input + row_off_bytes, x_bf16_addr),
                cfg.input_role, PatchRole::None, cfg.patch_slot_id);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, x_f32_addr, x_bf16_addr);
            emit_lmem_rmsnorm_fp32(st, tm, cfg.hidden, cfg.eps, x_f32_addr, gbc_addr, red_addr);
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

// ============================================================================
// 4-Core SwiGLU: out = silu(gate) * up
// ============================================================================

uint32_t emit_swiglu_4core(MultiCoreCmdBuffer& cmd_buf, const SwiGluConfig& cfg) {
    if (cfg.M == 0 || cfg.ffn_size == 0 || (cfg.ffn_size % (kCoreNum * 16)) != 0) {
        throw std::invalid_argument("SwiGluConfig: M > 0 and ffn_size must be multiple of 64");
    }

    const uint32_t w_core = cfg.ffn_size / kCoreNum;
    // Choose tm so 6 FP32 buffers + 2 BF16 buffers fit <= 256 KiB/lane
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 32u);
    while (tm_cap > 16u) {
        uint32_t bf_sz = lmem_tensor_bytes(tm_cap, w_core, TiuPrec::Bf16);
        uint32_t f32_sz = lmem_tensor_bytes(tm_cap, w_core, TiuPrec::Fp32);
        if (2 * bf_sz + 6 * f32_sz <= kLaneSize) break;
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }

    const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, w_core, TiuPrec::Bf16);
    const uint32_t f32_sz = lmem_tensor_bytes(tm_cap, w_core, TiuPrec::Fp32);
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

    for (uint32_t c = 0; c < kCoreNum; ++c) {
        auto& st = cmd_buf.core(c);
        const uint32_t col_off = c * w_core;

        for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
            uint32_t tm = std::min(tm_cap, cfg.M - m_off);
            uint64_t byte_off = (static_cast<uint64_t>(m_off) * cfg.ffn_size + col_off) * 2ULL;

            st.emit_dma_tensor(make_s2l_2d(tm, w_core, cfg.ffn_size, DmaFormat::Bf16,
                                           cfg.tag_gate, cfg.offset_gate + byte_off, gate_bf));
            st.emit_dma_tensor(make_s2l_2d(tm, w_core, cfg.ffn_size, DmaFormat::Bf16,
                                           cfg.tag_up, cfg.offset_up + byte_off, up_bf));

            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, w_core, gate_f, gate_bf);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, w_core, up_f, up_bf);

            // neg_f = clamp(-gate, -80, 80) -> exp(-gate)
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, w_core, neg_f, gate_f,
                          f32_bits(-1.0f));
            emit_lmem_fp32_exp(st, tm, w_core, neg_f, exp_f, tmp0, tmp1, tmp2);

            // denom = 1.0 + exp(-gate), sigmoid = rsqrt(denom)^2
            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, w_core, exp_f, exp_f,
                          f32_bits(1.0f));
            emit_rcp_pos_fp32(st, tm, w_core, tmp0, exp_f);

            // silu(gate) * up = (gate * sigmoid) * up
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, w_core, gate_f, gate_f, tmp0);
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, w_core, gate_f, gate_f, up_f);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, w_core, gate_bf, gate_f);

            st.emit_dma_tensor(make_l2s_2d(tm, w_core, cfg.ffn_size, DmaFormat::Bf16,
                                           gate_bf, cfg.tag_output, cfg.offset_output + byte_off));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 4-Core Residual Add: out = a + b
// ============================================================================

uint32_t emit_residual_add_4core(MultiCoreCmdBuffer& cmd_buf, const ResidualAddConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % (kCoreNum * 16)) != 0) {
        throw std::invalid_argument("ResidualAddConfig: M > 0 and hidden must be multiple of 64");
    }

    const uint32_t w_core = cfg.hidden / kCoreNum;
    const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
    const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, w_core, TiuPrec::Bf16);
    const uint32_t f32_sz = lmem_tensor_bytes(tm_cap, w_core, TiuPrec::Fp32);

    const uint32_t a_bf = 0;
    const uint32_t b_bf = a_bf + bf_sz;
    const uint32_t a_f = b_bf + bf_sz;
    const uint32_t b_f = a_f + f32_sz;
    const uint32_t peak_lmem = b_f + f32_sz;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("ResidualAdd LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < kCoreNum; ++c) {
        auto& st = cmd_buf.core(c);
        const uint32_t col_off = c * w_core;
        for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
            uint32_t tm = std::min(tm_cap, cfg.M - m_off);
            uint64_t byte_off = (static_cast<uint64_t>(m_off) * cfg.hidden + col_off) * 2ULL;

            st.emit_dma_tensor(make_s2l_2d(tm, w_core, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_a, cfg.offset_a + byte_off, a_bf));
            st.emit_dma_tensor(make_s2l_2d(tm, w_core, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_b, cfg.offset_b + byte_off, b_bf));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, w_core, a_f, a_bf);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, w_core, b_f, b_bf);
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, w_core, a_f, a_f, b_f);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, w_core, a_bf, a_f);
            st.emit_dma_tensor(make_l2s_2d(tm, w_core, cfg.hidden, DmaFormat::Bf16,
                                           a_bf, cfg.tag_output, cfg.offset_output + byte_off));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// Fused 4-Core QK-Norm + NEOX RoPE + KV Cache Write + GQA Online FlashAttention
// ============================================================================

uint32_t emit_gqa_attention_4core(MultiCoreCmdBuffer& cmd_buf, const GqaAttentionConfig& cfg) {
    if (cfg.M == 0 || cfg.kv_bucket == 0 || (cfg.kv_bucket % 64) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: M > 0 and kv_bucket must be multiple of 64");
    }
    if (cfg.n_kv_heads == 0 || (cfg.n_kv_heads % kCoreNum) != 0 ||
        cfg.n_heads == 0 || (cfg.n_heads % cfg.n_kv_heads) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: n_kv_heads must be divisible by 4 and divide n_heads");
    }
    if (cfg.head_dim == 0 || (cfg.head_dim % 32) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: head_dim must be multiple of 32");
    }

    const uint32_t D = cfg.head_dim;
    const uint32_t R = (cfg.rotary_dim > 0 && cfg.rotary_dim <= D) ? cfg.rotary_dim : D;
    if (R == 0 || (R % 16) != 0) {
        throw std::invalid_argument("GqaAttentionConfig: rotary_dim must be positive multiple of 16");
    }
    const uint32_t half_R = R / 2u;
    const uint32_t gqa = cfg.n_heads / cfg.n_kv_heads;
    const uint32_t kv_per_core = cfg.n_kv_heads / kCoreNum;
    const uint32_t q_total_dim = cfg.n_heads * D;
    const uint32_t q_proj_total_dim = cfg.attn_output_gate ? (q_total_dim * 2u) : q_total_dim;
    const uint32_t q_head_stride_in_q = cfg.attn_output_gate ? (D * 2u) : D;
    const uint32_t kv_total_dim = cfg.n_kv_heads * D;
    const uint64_t kv_head_stride_bytes = static_cast<uint64_t>(cfg.max_seq) * D * 2ULL;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    const bool is_decode = (cfg.M == 1u);
    const uint32_t B_q = is_decode ? gqa : std::min<uint32_t>(cfg.M, 32u);
    const uint32_t B_kv = is_decode ? std::min<uint32_t>(cfg.kv_bucket, 128u)
                                    : std::min<uint32_t>(cfg.kv_bucket, 64u);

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

    // RoPE cos/sin [B_q_rope, half_R] F32 (in decode: lane-broadcasted [16, half_R])
    const uint32_t cos0_addr = alloc_lmem(lmem_tensor_bytes(is_decode ? 1 : B_q, half_R, TiuPrec::Fp32));
    const uint32_t sin0_addr = alloc_lmem(lmem_tensor_bytes(is_decode ? 1 : B_q, half_R, TiuPrec::Fp32));
    const uint32_t cos_bc_addr = is_decode ? alloc_lmem(lmem_tensor_bytes(kNpuNum, half_R, TiuPrec::Fp32)) : cos0_addr;
    const uint32_t sin_bc_addr = is_decode ? alloc_lmem(lmem_tensor_bytes(kNpuNum, half_R, TiuPrec::Fp32)) : sin0_addr;

    // Q/K/V working buffers
    const uint32_t qk_bf_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t qk_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t qk_rot_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t rope_t0_addr = alloc_lmem(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32));
    const uint32_t rope_t1_addr = alloc_lmem(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32));

    // KV block buffers for FlashAttention
    const uint32_t k_blk_bf_addr = alloc_lmem(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));
    const uint32_t v_blk_bf_addr = alloc_lmem(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));

    // Attention score / softmax / accumulator buffers
    const uint32_t s_bf_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Bf16));
    const uint32_t s_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t0_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t1_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t2_addr = alloc_lmem(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t mask0_addr = alloc_lmem(lmem_tensor_bytes(is_decode ? 1 : B_q, B_kv, TiuPrec::Fp32));
    const uint32_t mask_bc_addr = is_decode ? alloc_lmem(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32)) : mask0_addr;

    const uint32_t o_acc_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t pv_bf_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t pv_f32_addr = alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t gate_t0_addr = cfg.attn_output_gate ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32)) : 0u;
    const uint32_t gate_t1_addr = cfg.attn_output_gate ? alloc_lmem(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32)) : 0u;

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

    const uint32_t peak_lmem = cursor;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("GQA FlashAttention LMEM exceeds 256 KiB/lane: " +
                                 std::to_string(peak_lmem));
    }

    auto emit_online_flash_blocks = [&](CoreCmdStream& st, uint32_t h_kv,
                                        uint32_t cur_bq, uint32_t q_row_off) {
        const uint64_t kv_head_off = static_cast<uint64_t>(h_kv) * kv_head_stride_bytes;
        const uint32_t num_kv_blocks = cfg.kv_bucket / B_kv;

        for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
            const uint32_t kv_off = blk * B_kv;
            const uint64_t kv_blk_byte_off = kv_head_off + static_cast<uint64_t>(kv_off) * D * 2ULL;

            // Load K_blk[B_kv, D] and V_blk[B_kv, D] from persistent KV Cache
            st.emit_dma_tensor(
                make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                            cfg.tag_kv_k_read, cfg.offset_kv_k_read + kv_blk_byte_off, k_blk_bf_addr),
                PatchRole::KvCacheK, PatchRole::None, cfg.slot_kv_k_read);
            st.emit_dma_tensor(
                make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                            cfg.tag_kv_v_read, cfg.offset_kv_v_read + kv_blk_byte_off, v_blk_bf_addr),
                PatchRole::KvCacheV, PatchRole::None, cfg.slot_kv_v_read);

            // Load Attention Mask [1 or cur_bq, B_kv] F32
            if (is_decode) {
                st.emit_dma_tensor(
                    make_s2l_2d(1, B_kv, cfg.kv_bucket, DmaFormat::Fp32,
                                cfg.tag_rope_mask,
                                cfg.offset_attn_mask + static_cast<uint64_t>(kv_off) * 4ULL,
                                mask0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, B_kv, mask_bc_addr, mask0_addr);
            } else {
                uint64_t m_off_b = (static_cast<uint64_t>(q_row_off) * cfg.kv_bucket + kv_off) * 4ULL;
                st.emit_dma_tensor(
                    make_s2l_2d(cur_bq, B_kv, cfg.kv_bucket, DmaFormat::Fp32,
                                cfg.tag_rope_mask, cfg.offset_attn_mask + m_off_b, mask0_addr));
            }

            // S_bf = Q_rot[cur_bq, D] @ K_blk[B_kv, D]^T  (sMM2::NT)
            st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, B_kv, B_kv, D,
                                 qk_bf_addr, k_blk_bf_addr, s_bf_addr));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, B_kv, s_f32_addr, s_bf_addr);
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, B_kv, s_f32_addr, s_f32_addr,
                          f32_bits(attn_scale));
            if (is_decode) {
                emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                s_f32_addr, s_f32_addr, mask_bc_addr);
            } else {
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                            s_f32_addr, s_f32_addr, mask0_addr);
            }

            // m_blk = max_w(S_f32)
            emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, B_kv, m_blk_addr, s_f32_addr);

            if (blk == 0) {
                // m_prev = m_blk
                // S_shifted = S_f32 - m_blk
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                s_f32_addr, s_f32_addr, m_blk_addr);
                emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, p_f32_addr,
                                   exp_t0_addr, exp_t1_addr, exp_t2_addr);
                // l_prev = sum_w(P_f32)
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv,
                              l_prev_addr, p_f32_addr);
                // Copy m_blk -> m_prev via Copy
                {
                    ArDesc cp;
                    cp.tsk_eu_typ = ArEuType::Copy;
                    cp.tsk_opd_num = 1;
                    cp.opt_res0_prec = TiuPrec::Fp32;
                    cp.opt_opd0_prec = TiuPrec::Fp32;
                    cp.res0_c = static_cast<uint16_t>(cur_bq);
                    cp.res0_w = 1;
                    cp.res0_addr = m_prev_addr;
                    cp.opd0_addr = m_blk_addr;
                    st.emit_ar(cp);
                }
                // P_bf = cast(P_f32); PV_bf = P_bf[cur_bq, B_kv] @ V_blk[B_kv, D] (sMM2::NN)
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, p_f32_addr);
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                     s_bf_addr, v_blk_bf_addr, pv_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, o_acc_f32_addr, pv_bf_addr);
            } else {
                // Online FlashAttention rescaling:
                // m_new = max(m_prev, m_blk)
                emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1,
                            m_new_addr, m_prev_addr, m_blk_addr);
                // alpha = exp(m_prev - m_new)
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1,
                            alpha_addr, m_prev_addr, m_new_addr);
                emit_lmem_fp32_exp(st, cur_bq, 1, alpha_addr, alpha_addr,
                                   col_t0_addr, col_t1_addr, col_t2_addr);
                // P_f32 = exp(S_f32 - m_new)
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                s_f32_addr, s_f32_addr, m_new_addr);
                emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, p_f32_addr,
                                   exp_t0_addr, exp_t1_addr, exp_t2_addr);
                // l_blk = sum_w(P_f32); l_prev = l_prev * alpha + l_blk
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv,
                              l_blk_addr, p_f32_addr);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1,
                            l_prev_addr, l_prev_addr, alpha_addr);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1,
                            l_prev_addr, l_prev_addr, l_blk_addr);
                // O_acc = O_acc * alpha + (P_bf @ V_blk)
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, p_f32_addr);
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                     s_bf_addr, v_blk_bf_addr, pv_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, pv_f32_addr, pv_bf_addr);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D,
                            o_acc_f32_addr, o_acc_f32_addr, pv_f32_addr);
                // m_prev = m_new
                {
                    ArDesc cp;
                    cp.tsk_eu_typ = ArEuType::Copy;
                    cp.tsk_opd_num = 1;
                    cp.opt_res0_prec = TiuPrec::Fp32;
                    cp.opt_opd0_prec = TiuPrec::Fp32;
                    cp.res0_c = static_cast<uint16_t>(cur_bq);
                    cp.res0_w = 1;
                    cp.res0_addr = m_prev_addr;
                    cp.opd0_addr = m_new_addr;
                    st.emit_ar(cp);
                }
            }
        }

        // Final normalization: O = O_acc * (1 / l_prev) (kept in o_acc_f32_addr for optional output gate)
        emit_rcp_pos_fp32(st, cur_bq, 1, alpha_addr, l_prev_addr);
        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                        o_acc_f32_addr, o_acc_f32_addr, alpha_addr);
        if (!cfg.attn_output_gate) {
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, pv_bf_addr, o_acc_f32_addr);
        }
    };

    for (uint32_t c = 0; c < kCoreNum; ++c) {
        auto& st = cmd_buf.core(c);

        // Load QK-Norm weights once per core if enabled
        if (cfg.has_qk_norm) {
            st.emit_dma_tensor(
                make_s2l_2d(1, D, D, DmaFormat::Fp32,
                            cfg.tag_qk_norm_w, cfg.offset_q_norm_w, qnw0_addr),
                PatchRole::Weight, PatchRole::None, cfg.slot_q_norm_w);
            emit_lane_bcast(st, TiuPrec::Fp32, D, qnw_bc_addr, qnw0_addr);

            st.emit_dma_tensor(
                make_s2l_2d(1, D, D, DmaFormat::Fp32,
                            cfg.tag_qk_norm_w, cfg.offset_k_norm_w, knw0_addr),
                PatchRole::Weight, PatchRole::None, cfg.slot_k_norm_w);
            emit_lane_bcast(st, TiuPrec::Fp32, D, knw_bc_addr, knw0_addr);
        }

        if (is_decode) {
            // Load single-token RoPE cos/sin [1, half_R] and lane-broadcast to 16 lanes
            st.emit_dma_tensor(
                make_s2l_2d(1, half_R, half_R, DmaFormat::Fp32,
                            cfg.tag_rope_mask, cfg.offset_rope_cos, cos0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, half_R, cos_bc_addr, cos0_addr);
            st.emit_dma_tensor(
                make_s2l_2d(1, half_R, half_R, DmaFormat::Fp32,
                            cfg.tag_rope_mask, cfg.offset_rope_sin, sin0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, half_R, sin_bc_addr, sin0_addr);

            for (uint32_t kh = 0; kh < kv_per_core; ++kh) {
                const uint32_t h_kv = c * kv_per_core + kh;
                const uint32_t h_q0 = h_kv * gqa;
                const uint64_t kv_head_off = static_cast<uint64_t>(h_kv) * kv_head_stride_bytes;

                // 1. Copy V[0, h_kv, 0..D-1] -> V_cache[h_kv, pos, 0..D-1]
                st.emit_dma_tensor(
                    make_s2l_2d(1, D, kv_total_dim, DmaFormat::Bf16,
                                cfg.tag_v, cfg.offset_v + static_cast<uint64_t>(h_kv) * D * 2ULL,
                                qk_bf_addr));
                st.emit_dma_tensor(
                    make_l2s_2d(1, D, D, DmaFormat::Bf16,
                                qk_bf_addr, cfg.tag_kv_v_write, cfg.offset_kv_v_write + kv_head_off),
                    PatchRole::None, PatchRole::KvCacheV, cfg.slot_kv_v_write);

                // 2. K: load -> QK-Norm -> (Partial) RoPE -> K_cache[h_kv, pos, 0..D-1]
                st.emit_dma_tensor(
                    make_s2l_2d(1, D, kv_total_dim, DmaFormat::Bf16,
                                cfg.tag_k, cfg.offset_k + static_cast<uint64_t>(h_kv) * D * 2ULL,
                                qk_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, D, qk_f32_addr, qk_bf_addr);
                if (cfg.has_qk_norm) {
                    emit_lmem_rmsnorm_fp32(st, 1, D, cfg.rms_eps, qk_f32_addr, knw_bc_addr, m_blk_addr);
                }
                emit_lmem_neox_rope_fp32(st, 1, D, R, qk_f32_addr, qk_rot_f32_addr,
                                         cos_bc_addr, sin_bc_addr, /*bcast_cos_c=*/true,
                                         rope_t0_addr, rope_t1_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1, D, qk_bf_addr, qk_rot_f32_addr);
                st.emit_dma_tensor(
                    make_l2s_2d(1, D, D, DmaFormat::Bf16,
                                qk_bf_addr, cfg.tag_kv_k_write, cfg.offset_kv_k_write + kv_head_off),
                    PatchRole::None, PatchRole::KvCacheK, cfg.slot_kv_k_write);

                // 3. Q group [gqa, D] (stride = D or 2*D when interleaved with Gate!):
                //    load -> QK-Norm -> (Partial) RoPE -> keep in qk_bf_addr
                st.emit_dma_tensor(
                    make_s2l_2d(gqa, D, q_head_stride_in_q, DmaFormat::Bf16,
                                cfg.tag_q,
                                cfg.offset_q + static_cast<uint64_t>(h_q0) * q_head_stride_in_q * 2ULL,
                                qk_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, D, qk_f32_addr, qk_bf_addr);
                if (cfg.has_qk_norm) {
                    emit_lmem_rmsnorm_fp32(st, gqa, D, cfg.rms_eps, qk_f32_addr, qnw_bc_addr, m_blk_addr);
                }
                emit_lmem_neox_rope_fp32(st, gqa, D, R, qk_f32_addr, qk_rot_f32_addr,
                                         cos_bc_addr, sin_bc_addr, /*bcast_cos_c=*/true,
                                         rope_t0_addr, rope_t1_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D, qk_bf_addr, qk_rot_f32_addr);

                // 4. Online FlashAttention across kv_bucket for all `gqa` Q heads at once
                emit_online_flash_blocks(st, h_kv, gqa, 0);

                // 5. Optional Qwen3.5 Attention Output Gate: O = O * sigmoid(Gate)
                if (cfg.attn_output_gate) {
                    st.emit_dma_tensor(
                        make_s2l_2d(gqa, D, q_head_stride_in_q, DmaFormat::Bf16,
                                    cfg.tag_q,
                                    cfg.offset_q + (static_cast<uint64_t>(h_q0) * q_head_stride_in_q + D) * 2ULL,
                                    qk_bf_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, gqa, D, qk_f32_addr, qk_bf_addr);
                    emit_lmem_fp32_sigmoid(st, gqa, D, qk_f32_addr, qk_rot_f32_addr,
                                           pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, gqa, D,
                                o_acc_f32_addr, o_acc_f32_addr, qk_rot_f32_addr);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, gqa, D, pv_bf_addr, o_acc_f32_addr);
                }

                // Store [gqa, D] contiguously to AttnOut[0, h_q0 * D]
                st.emit_dma_tensor(
                    make_l2s_2d(gqa, D, D, DmaFormat::Bf16,
                                pv_bf_addr, cfg.tag_out,
                                cfg.offset_out + static_cast<uint64_t>(h_q0) * D * 2ULL));
            }
        } else {
            // Prefill (M > 1) path
            for (uint32_t kh = 0; kh < kv_per_core; ++kh) {
                const uint32_t h_kv = c * kv_per_core + kh;
                const uint64_t kv_head_off = static_cast<uint64_t>(h_kv) * kv_head_stride_bytes;

                // Step A: Process K & V for all M tokens and write to KV cache
                for (uint32_t m_off = 0; m_off < cfg.M; m_off += B_q) {
                    uint32_t tm = std::min(B_q, cfg.M - m_off);

                    // Copy V[m_off..m_off+tm-1, h_kv, 0..D-1] -> V_cache[h_kv, pos + m_off]
                    uint64_t kv_in_off = (static_cast<uint64_t>(m_off) * kv_total_dim +
                                          static_cast<uint64_t>(h_kv) * D) * 2ULL;
                    uint64_t kv_dst_off = kv_head_off + static_cast<uint64_t>(m_off) * D * 2ULL;

                    st.emit_dma_tensor(
                        make_s2l_2d(tm, D, kv_total_dim, DmaFormat::Bf16,
                                    cfg.tag_v, cfg.offset_v + kv_in_off, qk_bf_addr));
                    st.emit_dma_tensor(
                        make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                    qk_bf_addr, cfg.tag_kv_v_write, cfg.offset_kv_v_write + kv_dst_off),
                        PatchRole::None, PatchRole::KvCacheV, cfg.slot_kv_v_write);

                    // Load cos/sin [tm, half_R] for tokens [m_off .. m_off+tm-1]
                    uint64_t cs_off = static_cast<uint64_t>(m_off) * half_R * 4ULL;
                    st.emit_dma_tensor(
                        make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                    cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos0_addr));
                    st.emit_dma_tensor(
                        make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                    cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin0_addr));

                    // K: load -> QK-Norm -> (Partial) RoPE -> K_cache[h_kv, pos + m_off]
                    st.emit_dma_tensor(
                        make_s2l_2d(tm, D, kv_total_dim, DmaFormat::Bf16,
                                    cfg.tag_k, cfg.offset_k + kv_in_off, qk_bf_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                    if (cfg.has_qk_norm) {
                        emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, qk_f32_addr, knw_bc_addr, m_blk_addr);
                    }
                    emit_lmem_neox_rope_fp32(st, tm, D, R, qk_f32_addr, qk_rot_f32_addr,
                                             cos0_addr, sin0_addr, /*bcast_cos_c=*/false,
                                             rope_t0_addr, rope_t1_addr);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_rot_f32_addr);
                    st.emit_dma_tensor(
                        make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                    qk_bf_addr, cfg.tag_kv_k_write, cfg.offset_kv_k_write + kv_dst_off),
                        PatchRole::None, PatchRole::KvCacheK, cfg.slot_kv_k_write);
                }

                // Step B: For each Q head in this GQA group, run Q-Norm + (Partial) RoPE + FlashAttention (+ Gate)
                for (uint32_t g = 0; g < gqa; ++g) {
                    const uint32_t h_q = h_kv * gqa + g;
                    for (uint32_t q_off = 0; q_off < cfg.M; q_off += B_q) {
                        uint32_t cur_bq = std::min(B_q, cfg.M - q_off);
                        uint64_t cs_off = static_cast<uint64_t>(q_off) * half_R * 4ULL;
                        uint64_t q_in_off = (static_cast<uint64_t>(q_off) * q_proj_total_dim +
                                             static_cast<uint64_t>(h_q) * q_head_stride_in_q) * 2ULL;
                        uint64_t out_off = (static_cast<uint64_t>(q_off) * q_total_dim +
                                            static_cast<uint64_t>(h_q) * D) * 2ULL;

                        st.emit_dma_tensor(
                            make_s2l_2d(cur_bq, half_R, half_R, DmaFormat::Fp32,
                                        cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos0_addr));
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_bq, half_R, half_R, DmaFormat::Fp32,
                                        cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin0_addr));

                        st.emit_dma_tensor(
                            make_s2l_2d(cur_bq, D, q_proj_total_dim, DmaFormat::Bf16,
                                        cfg.tag_q, cfg.offset_q + q_in_off, qk_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, qk_f32_addr, qk_bf_addr);
                        if (cfg.has_qk_norm) {
                            emit_lmem_rmsnorm_fp32(st, cur_bq, D, cfg.rms_eps,
                                                   qk_f32_addr, qnw_bc_addr, m_blk_addr);
                        }
                        emit_lmem_neox_rope_fp32(st, cur_bq, D, R, qk_f32_addr, qk_rot_f32_addr,
                                                 cos0_addr, sin0_addr, /*bcast_cos_c=*/false,
                                                 rope_t0_addr, rope_t1_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D,
                                     qk_bf_addr, qk_rot_f32_addr);

                        emit_online_flash_blocks(st, h_kv, cur_bq, q_off);

                        if (cfg.attn_output_gate) {
                            uint64_t gate_in_off = q_in_off + static_cast<uint64_t>(D) * 2ULL;
                            st.emit_dma_tensor(
                                make_s2l_2d(cur_bq, D, q_proj_total_dim, DmaFormat::Bf16,
                                            cfg.tag_q, cfg.offset_q + gate_in_off, qk_bf_addr));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D,
                                         qk_f32_addr, qk_bf_addr);
                            emit_lmem_fp32_sigmoid(st, cur_bq, D, qk_f32_addr, qk_rot_f32_addr,
                                                   pv_f32_addr, gate_t0_addr, gate_t1_addr, qk_f32_addr);
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                        o_acc_f32_addr, o_acc_f32_addr, qk_rot_f32_addr);
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D,
                                         pv_bf_addr, o_acc_f32_addr);
                        }

                        // Store [cur_bq, D] into AttnOut[q_off..q_off+cur_bq-1, h_q, 0..D-1]
                        st.emit_dma_tensor(
                            make_l2s_2d(cur_bq, D, q_total_dim, DmaFormat::Bf16,
                                        pv_bf_addr, cfg.tag_out, cfg.offset_out + out_off));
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

// ============================================================================
// Full 4-Core GDN (Gated DeltaNet) Core:
//   Conv1d(k=4) + SiLU + exp(g)/beta + L2Norm Q/K + Pure-FP32 Delta Rule + RMSNormGated * silu(z)
// ============================================================================

uint32_t emit_gdn_core_4core(MultiCoreCmdBuffer& cmd_buf, const GdnCoreConfig& cfg) {
    if (cfg.M == 0 || cfg.conv_kernel != 4u) {
        throw std::invalid_argument("GdnCoreConfig: M > 0 and conv_kernel == 4 required");
    }
    if (cfg.num_k_heads == 0 || (cfg.num_k_heads % kCoreNum) != 0 ||
        cfg.num_v_heads == 0 || (cfg.num_v_heads % kCoreNum) != 0 ||
        (cfg.num_v_heads % cfg.num_k_heads) != 0) {
        throw std::invalid_argument("GdnCoreConfig: head counts must be divisible by 4 and num_k_heads | num_v_heads");
    }
    if (cfg.head_dim == 0 || (cfg.head_dim % 16) != 0) {
        throw std::invalid_argument("GdnCoreConfig: head_dim must be multiple of 16");
    }

    const uint32_t D = cfg.head_dim;
    const uint32_t k_per_core = cfg.num_k_heads / kCoreNum;
    const uint32_t ratio = cfg.num_v_heads / cfg.num_k_heads;
    const uint32_t key_dim = cfg.num_k_heads * D;
    const uint32_t val_dim = cfg.num_v_heads * D;
    const uint32_t conv_dim = 2u * key_dim + val_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const bool is_decode = (cfg.M == 1u);

    uint32_t peak_lmem = 0;

    // ------------------------------------------------------------------------
    // Stage 1: Depthwise Causal Conv1d (k=4) + persistent conv_state + SiLU
    //   Each core owns its exact Q, K, V channel segments (zero cross-core barrier!)
    // ------------------------------------------------------------------------
    uint32_t s1_peak = 0;
    if (is_decode) {
        // Reshape contiguous segment W (512) as [16, W/16] for 100% 16-lane utilization
        const uint32_t max_seg_w = k_per_core * D;
        const uint32_t max_w16 = max_seg_w / kNpuNum;
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t r_sz = lmem_tensor_bytes(kNpuNum, max_w16, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(kNpuNum, max_w16, TiuPrec::Bf16);
        const uint32_t r0 = alloc(r_sz), r1 = alloc(r_sz), r2 = alloc(r_sz), r3 = alloc(r_sz);
        const uint32_t w_buf = alloc(r_sz);
        const uint32_t acc = alloc(r_sz);
        const uint32_t prod = alloc(r_sz);
        const uint32_t t0 = alloc(r_sz), t1 = alloc(r_sz), t2 = alloc(r_sz), t3 = alloc(r_sz);
        const uint32_t x_bf = alloc(bf_sz);
        s1_peak = cur;

        for (uint32_t c = 0; c < kCoreNum; ++c) {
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
                const uint32_t w16 = seg_w / kNpuNum;
                auto state_off = [&](uint32_t row) -> uint64_t {
                    return cfg.offset_conv_state +
                           (static_cast<uint64_t>(row) * conv_dim + seg_ch_off) * 4ULL;
                };
                auto weight_off = [&](uint32_t row) -> uint64_t {
                    return cfg.offset_conv_w +
                           (static_cast<uint64_t>(row) * conv_dim + seg_ch_off) * 4ULL;
                };

                // Load old conv_state[1..3] and new x_t
                st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               cfg.tag_conv_state, state_off(1), r0),
                                   PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
                st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               cfg.tag_conv_state, state_off(2), r1),
                                   PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
                st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               cfg.tag_conv_state, state_off(3), r2),
                                   PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
                st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Bf16,
                                               cfg.tag_act,
                                               cfg.offset_qkv + static_cast<uint64_t>(seg_ch_off) * 2ULL,
                                               x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w16, r3, x_bf);

                // Write updated conv_state[0..3] = [old1, old2, old3, x_t]
                st.emit_dma_tensor(make_l2s_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               r0, cfg.tag_conv_state, state_off(0)),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
                st.emit_dma_tensor(make_l2s_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               r1, cfg.tag_conv_state, state_off(1)),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
                st.emit_dma_tensor(make_l2s_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               r2, cfg.tag_conv_state, state_off(2)),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);
                st.emit_dma_tensor(make_l2s_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               r3, cfg.tag_conv_state, state_off(3)),
                                   PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);

                // Weighted sum: acc = sum_{k=0..3} r[k] * conv_w[k]
                const uint32_t rs[4] = {r0, r1, r2, r3};
                for (uint32_t k = 0; k < 4u; ++k) {
                    st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                                   cfg.tag_weights, weight_off(k), w_buf),
                                       PatchRole::Weight, PatchRole::None, cfg.slot_conv_w);
                    if (k == 0) {
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w16, acc, rs[k], w_buf);
                    } else {
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w16, prod, rs[k], w_buf);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w16, acc, acc, prod);
                    }
                }

                // SiLU(acc) = acc * sigmoid(acc)
                emit_lmem_fp32_sigmoid(st, kNpuNum, w16, acc, prod, t0, t1, t2, t3);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w16, acc, acc, prod);

                // Store to gdn_qkv_act[0, seg_ch_off..+seg_w] FP32
                st.emit_dma_tensor(make_l2s_2d(kNpuNum, w16, w16, DmaFormat::Fp32,
                                               acc, cfg.tag_act,
                                               cfg.offset_qkv_act + static_cast<uint64_t>(seg_ch_off) * 4ULL));
            }
        }
    } else {
        // Prefill (M > 1) path: assemble [3 + M, tw] in gdn_conv_buf, update conv_state, run causal k=4 conv + SiLU
        const uint32_t tw_cap = 256u;
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Bf16);
        const uint32_t x_bf = alloc(bf_sz);
        const uint32_t x_f = alloc(f_sz);
        const uint32_t acc = alloc(f_sz);
        const uint32_t prod = alloc(f_sz);
        const uint32_t t0 = alloc(f_sz), t1 = alloc(f_sz), t2 = alloc(f_sz), t3 = alloc(f_sz);
        const uint32_t w0 = alloc(lmem_tensor_bytes(1, tw_cap, TiuPrec::Fp32));
        const uint32_t w_bc = alloc(lmem_tensor_bytes(kNpuNum, tw_cap, TiuPrec::Fp32));
        const uint32_t st4 = alloc(lmem_tensor_bytes(4u, tw_cap, TiuPrec::Fp32));
        s1_peak = cur;

        for (uint32_t c = 0; c < kCoreNum; ++c) {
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

                    // 1. Copy conv_state[1..3, ch] -> conv_buf[0..2, ch]
                    st.emit_dma_tensor(make_s2l_2d(3u, tw, conv_dim, DmaFormat::Fp32,
                                                   cfg.tag_conv_state,
                                                   cfg.offset_conv_state + (static_cast<uint64_t>(1u) * conv_dim + ch) * 4ULL,
                                                   st4),
                                       PatchRole::Custom, PatchRole::None, cfg.slot_conv_state);
                    st.emit_dma_tensor(make_l2s_2d(3u, tw, conv_dim, DmaFormat::Fp32,
                                                   st4, cfg.tag_act,
                                                   cfg.offset_conv_buf + static_cast<uint64_t>(ch) * 4ULL));

                    // 2. Cast qkv[0..M-1, ch] BF16 -> FP32 into conv_buf[3..M+2, ch]
                    for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                        uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                        st.emit_dma_tensor(make_s2l_2d(tm, tw, conv_dim, DmaFormat::Bf16,
                                                       cfg.tag_act,
                                                       cfg.offset_qkv + (static_cast<uint64_t>(m_off) * conv_dim + ch) * 2ULL,
                                                       x_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, x_f, x_bf);
                        st.emit_dma_tensor(make_l2s_2d(tm, tw, conv_dim, DmaFormat::Fp32,
                                                       x_f, cfg.tag_act,
                                                       cfg.offset_conv_buf + (static_cast<uint64_t>(m_off + 3u) * conv_dim + ch) * 4ULL));
                    }

                    // 3. Save last 4 rows conv_buf[M-1..M+2, ch] -> conv_state[0..3, ch]
                    st.emit_dma_tensor(make_s2l_2d(4u, tw, conv_dim, DmaFormat::Fp32,
                                                   cfg.tag_act,
                                                   cfg.offset_conv_buf + (static_cast<uint64_t>(cfg.M - 1u) * conv_dim + ch) * 4ULL,
                                                   st4));
                    st.emit_dma_tensor(make_l2s_2d(4u, tw, conv_dim, DmaFormat::Fp32,
                                                   st4, cfg.tag_conv_state,
                                                   cfg.offset_conv_state + static_cast<uint64_t>(ch) * 4ULL),
                                       PatchRole::None, PatchRole::Custom, cfg.slot_conv_state);

                    // 4. Causal depthwise conv1d + SiLU over M tokens
                    for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                        uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                        for (uint32_t k = 0; k < 4u; ++k) {
                            st.emit_dma_tensor(make_s2l_2d(1u, tw, conv_dim, DmaFormat::Fp32,
                                                           cfg.tag_weights,
                                                           cfg.offset_conv_w + (static_cast<uint64_t>(k) * conv_dim + ch) * 4ULL,
                                                           w0),
                                               PatchRole::Weight, PatchRole::None, cfg.slot_conv_w);
                            emit_lane_bcast(st, TiuPrec::Fp32, tw, w_bc, w0);
                            st.emit_dma_tensor(make_s2l_2d(tm, tw, conv_dim, DmaFormat::Fp32,
                                                           cfg.tag_act,
                                                           cfg.offset_conv_buf + (static_cast<uint64_t>(m_off + k) * conv_dim + ch) * 4ULL,
                                                           x_f));
                            if (k == 0) {
                                emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, acc, x_f, w_bc);
                            } else {
                                emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, prod, x_f, w_bc);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, acc, acc, prod);
                            }
                        }
                        emit_lmem_fp32_sigmoid(st, tm, tw, acc, prod, t0, t1, t2, t3);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, acc, acc, prod);
                        st.emit_dma_tensor(make_l2s_2d(tm, tw, conv_dim, DmaFormat::Fp32,
                                                       acc, cfg.tag_act,
                                                       cfg.offset_qkv_act + (static_cast<uint64_t>(m_off) * conv_dim + ch) * 4ULL));
                    }
                }
            }
        }
    }
    peak_lmem = std::max(peak_lmem, s1_peak);

    // ------------------------------------------------------------------------
    // Stage 2: Compute exp_g = exp(neg_a * softplus(alpha + dt_bias)) and beta = sigmoid(beta_in)
    //   Each core processes its own `ratio` blocks of `k_per_core` V-heads (matching GGUF [ratio, n_k] layout!)
    // ------------------------------------------------------------------------
    {
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_tensor_bytes(tm_cap, k_per_core, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, k_per_core, TiuPrec::Bf16);
        const uint32_t in_bf = alloc(bf_sz);
        const uint32_t x_f = alloc(f_sz);
        const uint32_t out_f = alloc(f_sz);
        const uint32_t t0 = alloc(f_sz), t1 = alloc(f_sz), t2 = alloc(f_sz), t3 = alloc(f_sz), t4 = alloc(f_sz);
        const uint32_t na0 = alloc(lmem_tensor_bytes(1u, k_per_core, TiuPrec::Fp32));
        const uint32_t na_bc = alloc(lmem_tensor_bytes(kNpuNum, k_per_core, TiuPrec::Fp32));
        const uint32_t dt0 = alloc(lmem_tensor_bytes(1u, k_per_core, TiuPrec::Fp32));
        const uint32_t dt_bc = alloc(lmem_tensor_bytes(kNpuNum, k_per_core, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < kCoreNum; ++c) {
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

                    // exp_g
                    st.emit_dma_tensor(make_s2l_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Bf16,
                                                   cfg.tag_act,
                                                   cfg.offset_alpha + (static_cast<uint64_t>(m_off) * cfg.num_v_heads + vh0) * 2ULL,
                                                   in_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, k_per_core, x_f, in_bf);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, k_per_core, x_f, x_f, dt_bc);
                    emit_lmem_fp32_softplus(st, tm, k_per_core, x_f, out_f, t0, t1, t2, t3, t4);
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, k_per_core, out_f, out_f, na_bc);
                    emit_lmem_fp32_exp(st, tm, k_per_core, out_f, out_f, t0, t1, t2);
                    st.emit_dma_tensor(make_l2s_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                                   out_f, cfg.tag_act,
                                                   cfg.offset_gb_buf + (static_cast<uint64_t>(m_off) * cfg.num_v_heads + vh0) * 4ULL));

                    // beta = sigmoid(beta_in)
                    st.emit_dma_tensor(make_s2l_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Bf16,
                                                   cfg.tag_act,
                                                   cfg.offset_beta + (static_cast<uint64_t>(m_off) * cfg.num_v_heads + vh0) * 2ULL,
                                                   in_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, k_per_core, x_f, in_bf);
                    emit_lmem_fp32_sigmoid(st, tm, k_per_core, x_f, out_f, t0, t1, t2, t3);
                    st.emit_dma_tensor(make_l2s_2d(tm, k_per_core, cfg.num_v_heads, DmaFormat::Fp32,
                                                   out_f, cfg.tag_act,
                                                   cfg.offset_gb_buf + (static_cast<uint64_t>(cfg.M + m_off) * cfg.num_v_heads + vh0) * 4ULL));
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: L2-Norm Q (with 1/sqrt(D) scale) & K in-place inside gdn_qkv_act
    // ------------------------------------------------------------------------
    {
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_f = alloc(lmem_tensor_bytes(tm_cap, D, TiuPrec::Fp32));
        const uint32_t red = alloc(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < kCoreNum; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                const uint32_t kh = c * k_per_core + kh_l;
                for (uint32_t is_k = 0; is_k < 2u; ++is_k) {
                    const uint32_t ch = (is_k ? key_dim : 0u) + kh * D;
                    for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                        uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                        uint64_t off = cfg.offset_qkv_act +
                                       (static_cast<uint64_t>(m_off) * conv_dim + ch) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(tm, D, conv_dim, DmaFormat::Fp32,
                                                       cfg.tag_act, off, x_f));
                        emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, tm, D, red, x_f);
                        emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(1e-6f));
                        emit_rsqrt_fp32(st, tm, 1u, red, red);
                        if (!is_k) {
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(q_scale));
                        }
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, D, x_f, x_f, red);
                        st.emit_dma_tensor(make_l2s_2d(tm, D, conv_dim, DmaFormat::Fp32,
                                                       x_f, cfg.tag_act, off));
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4: Pure-FP32 LMEM-Resident Gated Delta Rule Recurrence
    //   S_T[v=128, k=128] loaded once per head per chunk, updated across t=0..M-1, stored once!
    // ------------------------------------------------------------------------
    {
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t mat_sz = lmem_tensor_bytes(D, D, TiuPrec::Fp32);
        const uint32_t col_sz = lmem_tensor_bytes(D, 1u, TiuPrec::Fp32);
        const uint32_t row1_sz = lmem_tensor_bytes(1u, D, TiuPrec::Fp32);
        const uint32_t rowbc_sz = lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32);
        const uint32_t sc1_sz = lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32);
        const uint32_t scbc_sz = lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32);

        const uint32_t s_mat = alloc(mat_sz);
        const uint32_t tmp_mat = alloc(mat_sz);
        const uint32_t q0 = alloc(row1_sz), q_bc = alloc(rowbc_sz);
        const uint32_t k0 = alloc(row1_sz), k_bc = alloc(rowbc_sz);
        const uint32_t v_col = alloc(col_sz);
        const uint32_t kv_mem = alloc(col_sz);
        const uint32_t delta = alloc(col_sz);
        const uint32_t o_col = alloc(col_sz);
        const uint32_t eg0 = alloc(sc1_sz), eg_bc = alloc(scbc_sz);
        const uint32_t bt0 = alloc(sc1_sz), bt_bc = alloc(scbc_sz);
        peak_lmem = std::max(peak_lmem, cur);

        const uint64_t head_state_bytes = static_cast<uint64_t>(D) * D * 4ULL;

        for (uint32_t c = 0; c < kCoreNum; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t r = 0; r < ratio; ++r) {
                for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                    const uint32_t kh = c * k_per_core + kh_l;
                    const uint32_t vh = r * cfg.num_k_heads + kh; // GGUF [ratio, n_k] -> kh = vh % n_k
                    const uint64_t state_off = cfg.offset_rec_state + static_cast<uint64_t>(vh) * head_state_bytes;

                    // Load persistent S_T[D, D] FP32 once for this head
                    st.emit_dma_tensor(make_s2l_2d(D, D, D, DmaFormat::Fp32,
                                                   cfg.tag_rec_state, state_off, s_mat),
                                       PatchRole::Custom, PatchRole::None, cfg.slot_rec_state);

                    for (uint32_t t = 0; t < cfg.M; ++t) {
                        const uint64_t q_off = cfg.offset_qkv_act +
                                               (static_cast<uint64_t>(t) * conv_dim + kh * D) * 4ULL;
                        const uint64_t k_off = cfg.offset_qkv_act +
                                               (static_cast<uint64_t>(t) * conv_dim + key_dim + kh * D) * 4ULL;
                        const uint64_t v_off = cfg.offset_qkv_act +
                                               (static_cast<uint64_t>(t) * conv_dim + 2u * key_dim + vh * D) * 4ULL;
                        const uint64_t eg_off = cfg.offset_gb_buf +
                                                (static_cast<uint64_t>(t) * cfg.num_v_heads + vh) * 4ULL;
                        const uint64_t bt_off = cfg.offset_gb_buf +
                                                (static_cast<uint64_t>(cfg.M + t) * cfg.num_v_heads + vh) * 4ULL;
                        const uint64_t o_off = cfg.offset_o_buf +
                                               (static_cast<uint64_t>(t) * val_dim + vh * D) * 4ULL;

                        st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, q_off, q0));
                        st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, k_off, k0));
                        st.emit_dma_tensor(make_s2l_2d(D, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, v_off, v_col));
                        st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, eg_off, eg0));
                        st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, bt_off, bt0));

                        emit_lane_bcast(st, TiuPrec::Fp32, D, q_bc, q0);
                        emit_lane_bcast(st, TiuPrec::Fp32, D, k_bc, k0);
                        emit_lane_bcast(st, TiuPrec::Fp32, 1u, eg_bc, eg0);
                        emit_lane_bcast(st, TiuPrec::Fp32, 1u, bt_bc, bt0);

                        // 1. S_T = S_T * exp(g)
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, D, s_mat, s_mat, eg_bc);
                        // 2. kv_mem = S_T @ k
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, D, D, tmp_mat, s_mat, k_bc);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, D, D, kv_mem, tmp_mat);
                        // 3. delta = (v - kv_mem) * beta
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, D, 1u, delta, v_col, kv_mem);
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, D, 1u, delta, delta, bt_bc);
                        // 4. S_T = S_T + outer(delta, k)
                        emit_ar_outer_mul(st, TiuPrec::Fp32, D, D, tmp_mat, delta, k_bc);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, D, D, s_mat, s_mat, tmp_mat);
                        // 5. o = S_T @ q
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, D, D, tmp_mat, s_mat, q_bc);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, D, D, o_col, tmp_mat);

                        // Store o[t, vh*D..+D] directly as [D, 1] with dst_cstride=1
                        st.emit_dma_tensor(make_l2s_2d(D, 1u, 1u, DmaFormat::Fp32,
                                                       o_col, cfg.tag_act, o_off));
                    }

                    // Store updated persistent S_T[D, D] FP32 back to ION
                    st.emit_dma_tensor(make_l2s_2d(D, D, D, DmaFormat::Fp32,
                                                   s_mat, cfg.tag_rec_state, state_off),
                                       PatchRole::None, PatchRole::Custom, cfg.slot_rec_state);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 5: RMSNormGated(o) * silu(z) -> BF16 attn_out [M, val_dim]
    // ------------------------------------------------------------------------
    {
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_tensor_bytes(tm_cap, D, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, D, TiuPrec::Bf16);
        const uint32_t o_f = alloc(f_sz);
        const uint32_t z_bf = alloc(bf_sz);
        const uint32_t z_f = alloc(f_sz);
        const uint32_t sig_f = alloc(f_sz);
        const uint32_t t0 = alloc(f_sz), t1 = alloc(f_sz), t2 = alloc(f_sz), t3 = alloc(f_sz);
        const uint32_t red = alloc(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t nw0 = alloc(lmem_tensor_bytes(1u, D, TiuPrec::Fp32));
        const uint32_t nw_bc = alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < kCoreNum; ++c) {
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_ssm_norm, nw0),
                               PatchRole::Weight, PatchRole::None, cfg.slot_ssm_norm);
            emit_lane_bcast(st, TiuPrec::Fp32, D, nw_bc, nw0);

            for (uint32_t r = 0; r < ratio; ++r) {
                for (uint32_t kh_l = 0; kh_l < k_per_core; ++kh_l) {
                    const uint32_t vh = r * cfg.num_k_heads + c * k_per_core + kh_l;
                    for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                        uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                        uint64_t o_off = cfg.offset_o_buf +
                                         (static_cast<uint64_t>(m_off) * val_dim + vh * D) * 4ULL;
                        uint64_t z_off = cfg.offset_z +
                                         (static_cast<uint64_t>(m_off) * val_dim + vh * D) * 2ULL;
                        uint64_t out_off = cfg.offset_out +
                                           (static_cast<uint64_t>(m_off) * val_dim + vh * D) * 2ULL;

                        st.emit_dma_tensor(make_s2l_2d(tm, D, val_dim, DmaFormat::Fp32,
                                                       cfg.tag_act, o_off, o_f));
                        emit_lmem_rmsnorm_fp32(st, tm, D, cfg.rms_eps, o_f, nw_bc, red);

                        st.emit_dma_tensor(make_s2l_2d(tm, D, val_dim, DmaFormat::Bf16,
                                                       cfg.tag_act, z_off, z_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, z_f, z_bf);
                        emit_lmem_fp32_sigmoid(st, tm, D, z_f, sig_f, t0, t1, t2, t3);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, D, z_f, z_f, sig_f);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, D, o_f, o_f, z_f);

                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, z_bf, o_f);
                        st.emit_dma_tensor(make_l2s_2d(tm, D, val_dim, DmaFormat::Bf16,
                                                       z_bf, cfg.tag_act, out_off));
                    }
                }
            }
        }
    }

    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("GDN core LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

} // namespace cv84x6
