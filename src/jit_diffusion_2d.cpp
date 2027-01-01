#include "cv84x6/jit_diffusion_2d.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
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

void partition_balanced(uint32_t total, uint32_t num_cores,
                        uint32_t* out_start, uint32_t* out_len) {
    uint32_t base = total / num_cores;
    uint32_t rem = total % num_cores;
    uint32_t pos = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        uint32_t len = base + (c < rem ? 1u : 0u);
        out_start[c] = pos;
        out_len[c] = len;
        pos += len;
    }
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

DmaTensorDesc make_ddr_fill_const_2d(uint32_t rows, uint32_t cols, uint32_t dst_row_stride,
                                     DmaFormat fmt, uint32_t const_val,
                                     uint8_t dst_tag, uint64_t dst_byte_off) {
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.fill_constant_en = 1;
    d.constant_value = const_val;
    d.src_data_format = fmt;
    d.src_nsize = 1;
    d.src_csize = 1;
    d.src_hsize = 1;
    d.src_wsize = 1;
    d.dst_nsize = 1;
    d.dst_csize = 1;
    d.dst_hsize = static_cast<uint16_t>(rows);
    d.dst_wsize = static_cast<uint16_t>(cols);
    d.dst_nstride = rows * dst_row_stride;
    d.dst_cstride = rows * dst_row_stride;
    d.dst_hstride = dst_row_stride;
    d.dst_wstride = 1;
    d.src_addr = 0;
    d.dst_addr = make_tagged_addr(dst_tag, dst_byte_off);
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

void emit_ar_bcast_c_and_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                           uint32_t c, uint32_t w,
                           uint32_t dst, uint32_t s0_lane_bc, uint32_t s1_col) {
    const uint32_t eu = prec_eu_elems(prec);
    const uint32_t slices = div_up(c, kNpuNum);
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd0_str = ShortStride::UserStride;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = s0_lane_bc;
    a.opd1_addr = s1_col;
    a.opd0_n_str = 0;
    a.opd0_c_str = 0;
    a.opd0_h_str = 0;
    a.opd0_w_str = 1;
    a.opd1_n_str = slices * eu;
    a.opd1_c_str = eu;
    a.opd1_h_str = 0;
    a.opd1_w_str = 0;
    st.emit_ar(a);
}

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

void emit_rcp_pos_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t src) {
    emit_rsqrt_fp32(st, c, w, dst, src);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, dst, dst, dst);
}

Mm2Desc make_mm2(Mm2EuType eu, uint32_t res_c, uint32_t res_w,
                 uint32_t opd1_c, uint32_t opd1_w,
                 uint32_t opd0_addr, uint32_t opd1_addr, uint32_t res0_addr,
                 TiuPrec res_prec = TiuPrec::Fp32, bool res_add = false) {
    Mm2Desc m;
    m.tsk_eu_typ = eu;
    m.opt_opd0_prec = TiuPrec::Bf16;
    m.opt_opd1_prec = TiuPrec::Bf16;
    m.opt_res0_prec = res_prec;
    m.opt_opd2_const = 1;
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

// In-LMEM FP32 SiLU: out = x * sigmoid(x) (uses 4 tmp buffers of shape [c, w] FP32)
void emit_lmem_fp32_silu(CoreCmdStream& st, uint32_t c, uint32_t w,
                         uint32_t x_addr, uint32_t out_addr,
                         uint32_t sig_addr, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    emit_lmem_fp32_sigmoid(st, c, w, x_addr, sig_addr, t0, t1, t2, t3);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_addr, x_addr, sig_addr);
}

// In-LMEM FP32 RMSNorm (with optional lane-broadcasted gamma_bc [1, 16, 1, w])
void emit_lmem_rmsnorm_fp32_opt(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                                uint32_t x_f32, uint32_t gamma_bc, bool has_weight,
                                uint32_t red_buf) {
    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf,
                  f32_bits(1.0f / static_cast<float>(w)));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(eps));
    emit_rsqrt_fp32(st, c, 1, red_buf, red_buf);
    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);
    if (has_weight) {
        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, gamma_bc);
    }
}

// In-LMEM FP32 LayerNorm (with optional gamma_bc / beta_bc)
void emit_lmem_layernorm_fp32_opt(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                                  uint32_t x_f32, uint32_t gamma_bc, uint32_t beta_bc,
                                  bool has_weight, bool has_bias, uint32_t red_buf) {
    const float inv_w = 1.0f / static_cast<float>(w);
    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(inv_w));
    emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);
    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(inv_w));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(eps));
    emit_rsqrt_fp32(st, c, 1, red_buf, red_buf);
    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);
    if (has_weight) {
        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, gamma_bc);
    }
    if (has_bias) {
        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, c, w, x_f32, x_f32, beta_bc);
    }
}

// In-LMEM Interleaved RoPE (pairs (2i, 2i+1)) for arbitrary head_dim (multiple of 8) & rot_dim (even)
void emit_lmem_interleaved_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                                     uint32_t rot_dim, uint32_t x_f32, uint32_t y_f32,
                                     uint32_t cos_addr, uint32_t sin_addr,
                                     uint32_t t0, uint32_t t1) {
    const uint32_t half = rot_dim / 2u;
    const uint32_t hd_eu = align_up(head_dim, prec_eu_elems(TiuPrec::Fp32));
    const uint32_t slices = div_up(c, kNpuNum);

    if (rot_dim < head_dim) {
        emit_ar_copy(st, TiuPrec::Fp32, c, head_dim, y_f32, x_f32);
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
        a.opd0_n_str = slices * hd_eu;
        a.opd0_c_str = hd_eu;
        a.opd0_h_str = 0;
        a.opd0_w_str = 2;
        a.short_opd1_str = ShortStride::AlignEu;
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
        a.res0_n_str = slices * hd_eu;
        a.res0_c_str = hd_eu;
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

    mul_stride2(t0, x_f32 + 4u, cos_addr);
    mul_stride2(t1, x_f32, sin_addr);
    store_stride2(ArEuType::Add, y_f32 + 4u, t0, t1);
}

// In-LMEM NeoX half-split RoPE (pairs (i, i + rot_dim/2)) for EU-aligned half (rot_dim % 16 == 0)
void emit_lmem_neox_half_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                                   uint32_t rot_dim, uint32_t x_f32, uint32_t y_f32,
                                   uint32_t cos_addr, uint32_t sin_addr,
                                   uint32_t t0, uint32_t t1) {
    const uint32_t half = rot_dim / 2u;
    const uint32_t half_bytes = half * 4u;
    const uint32_t hd_eu = align_up(head_dim, prec_eu_elems(TiuPrec::Fp32));
    const uint32_t slices = div_up(c, kNpuNum);

    if (rot_dim < head_dim) {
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
        a.opd0_n_str = slices * hd_eu;
        a.opd0_c_str = hd_eu;
        a.opd0_h_str = 0;
        a.opd0_w_str = 1;
        a.short_opd1_str = ShortStride::AlignEu;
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
        a.res0_n_str = slices * hd_eu;
        a.res0_c_str = hd_eu;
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

// Elementwise 4-core BF16 post-activation (SiLU / GELU / GELU_ERF / ReLU) + optional residual add
uint32_t emit_elemwise_post_4core(MultiCoreCmdBuffer& cmd_buf,
                                  uint32_t total_rows, uint32_t cols,
                                  uint8_t tag_x, uint64_t off_x,
                                  bool add_res, uint8_t tag_res, uint64_t off_res,
                                  DiffusionActKind act,
                                  uint8_t tag_out, uint64_t off_out,
                                  bool emit_barrier, uint16_t msg_id,
                                  bool act_after_residual = false) {
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum] = {0}, r_len[kCoreNum] = {0};
    partition_balanced(total_rows, num_cores, r_start, r_len);
    const uint32_t max_r = *std::max_element(r_len, r_len + num_cores);
    if (max_r == 0 || cols == 0) return 0;

    // Tile across cols if cols is huge, otherwise full row
    const uint32_t w_tile = std::min<uint32_t>(cols, 1024u);
    auto calc_lmem = [&](uint32_t tr) -> uint32_t {
        uint32_t used = lmem_tensor_bytes(tr, w_tile, TiuPrec::Bf16) +
                        lmem_tensor_bytes(tr, w_tile, TiuPrec::Fp32);
        if (add_res) {
            used += lmem_tensor_bytes(tr, w_tile, TiuPrec::Bf16) +
                    lmem_tensor_bytes(tr, w_tile, TiuPrec::Fp32);
        }
        if (act == DiffusionActKind::Silu || act == DiffusionActKind::GeluErf) {
            used += 5u * lmem_tensor_bytes(tr, w_tile, TiuPrec::Fp32);
        } else if (act == DiffusionActKind::GeluTanh) {
            used += 4u * lmem_tensor_bytes(tr, w_tile, TiuPrec::Fp32);
        }
        return used;
    };
    uint32_t tr_cap = std::min<uint32_t>(max_r, 64u);
    while (tr_cap > 16u && calc_lmem(tr_cap) > kLaneSize) {
        tr_cap = std::max<uint32_t>(16u, tr_cap / 2u);
    }
    while (tr_cap > 1u && calc_lmem(tr_cap) > kLaneSize) {
        tr_cap = std::max<uint32_t>(1u, tr_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
    const uint32_t r_bf = add_res ? alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Bf16)) : 0u;
    const uint32_t r_f  = add_res ? alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32)) : 0u;
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    if (act == DiffusionActKind::Silu || act == DiffusionActKind::GeluErf) {
        t0 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
        t1 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
        t2 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
        t3 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
        t4 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
    } else if (act == DiffusionActKind::GeluTanh) {
        t0 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
        t1 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
        t2 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
        t3 = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
    }
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_elemwise_post_4core LMEM exceeds 256 KiB/lane");
    }

    auto apply_lmem_act = [&](CoreCmdStream& st, uint32_t tr, uint32_t tw) {
        if (act == DiffusionActKind::Silu) {
            emit_lmem_fp32_silu(st, tr, tw, x_f, x_f, t4, t0, t1, t2, t3);
        } else if (act == DiffusionActKind::GeluTanh) {
            emit_lmem_fp32_gelu_tanh(st, tr, tw, x_f, x_f, t0, t1, t2, t3);
        } else if (act == DiffusionActKind::GeluErf) {
            emit_lmem_fp32_gelu_erf(st, tr, tw, x_f, x_f, t0, t1, t2, t3, t4);
        } else if (act == DiffusionActKind::Relu) {
            emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tr, tw, x_f, x_f, f32_bits(0.0f));
        }
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (r_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t lr = 0; lr < r_len[c]; lr += tr_cap) {
            const uint32_t tr = std::min(tr_cap, r_len[c] - lr);
            const uint32_t row0 = r_start[c] + lr;
            for (uint32_t cw = 0; cw < cols; cw += w_tile) {
                const uint32_t tw = std::min(w_tile, cols - cw);
                const uint64_t boff = (static_cast<uint64_t>(row0) * cols + cw) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tr, tw, cols, DmaFormat::Bf16, tag_x, off_x + boff, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, tw, x_f, x_bf);
                if (!act_after_residual) apply_lmem_act(st, tr, tw);
                if (add_res) {
                    st.emit_dma_tensor(make_s2l_2d(tr, tw, cols, DmaFormat::Bf16, tag_res, off_res + boff, r_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, tw, r_f, r_bf);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tr, tw, x_f, x_f, r_f);
                }
                if (act_after_residual) apply_lmem_act(st, tr, tw);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tr, tw, x_bf, x_f);
                st.emit_dma_tensor(make_l2s_2d(tr, tw, cols, DmaFormat::Bf16, x_bf, tag_out, off_out + boff));
            }
        }
    }
    if (emit_barrier) {
        cmd_buf.emit_all_cores_barrier(msg_id);
    }
    return cur;
}

// Broadcast add [N, C] F32 channel bias onto NCHW [N, C, H, W] BF16 in-place
uint32_t emit_nchw_channel_bias_add_4core(MultiCoreCmdBuffer& cmd_buf,
                                          uint32_t N, uint32_t C, uint32_t H, uint32_t W,
                                          uint8_t tag_act, uint64_t off_act,
                                          uint8_t tag_bias, uint64_t off_bias,
                                          bool emit_barrier, uint16_t msg_id) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t total_nc = N * C;
    const uint32_t HW = H * W;
    uint32_t nc_start[kCoreNum] = {0}, nc_len[kCoreNum] = {0};
    partition_balanced(total_nc, num_cores, nc_start, nc_len);
    if (HW == 0 || total_nc == 0) return 0;

    const uint32_t w_chunk = std::min<uint32_t>(HW, 512u);
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
    const uint32_t b0   = alloc(lmem_tensor_bytes(1, 1, TiuPrec::Fp32));
    const uint32_t b_bc = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (nc_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        for (uint32_t i = 0; i < nc_len[core]; ++i) {
            const uint32_t nc = nc_start[core] + i;
            const uint64_t base_off = static_cast<uint64_t>(nc) * HW * 2ULL;
            st.emit_dma_tensor(make_s2l_2d(1, 1, 1, DmaFormat::Fp32,
                                           tag_bias, off_bias + static_cast<uint64_t>(nc) * 4ULL, b0));
            emit_lane_bcast(st, TiuPrec::Fp32, 1, b_bc, b0);

            const uint32_t full_chunks = HW / w_chunk;
            const uint32_t rem = HW % w_chunk;
            for (uint32_t ch = 0; ch < full_chunks; ch += kNpuNum) {
                const uint32_t r = std::min<uint32_t>(kNpuNum, full_chunks - ch);
                const uint64_t coff = base_off + static_cast<uint64_t>(ch) * w_chunk * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(r, w_chunk, w_chunk, DmaFormat::Bf16, tag_act, off_act + coff, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, r, w_chunk, x_f, x_bf);
                emit_ar_bcast_scalar(st, ArEuType::Add, TiuPrec::Fp32, r, w_chunk, x_f, x_f, b_bc);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, r, w_chunk, x_bf, x_f);
                st.emit_dma_tensor(make_l2s_2d(r, w_chunk, w_chunk, DmaFormat::Bf16, x_bf, tag_act, off_act + coff));
            }
            if (rem > 0) {
                const uint64_t coff = base_off + static_cast<uint64_t>(full_chunks) * w_chunk * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(1, rem, rem, DmaFormat::Bf16, tag_act, off_act + coff, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, rem, x_f, x_bf);
                emit_ar_bcast_scalar(st, ArEuType::Add, TiuPrec::Fp32, 1, rem, x_f, x_f, b_bc);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1, rem, x_bf, x_f);
                st.emit_dma_tensor(make_l2s_2d(1, rem, rem, DmaFormat::Bf16, x_bf, tag_act, off_act + coff));
            }
        }
    }
    if (emit_barrier) {
        cmd_buf.emit_all_cores_barrier(msg_id);
    }
    return cur;
}

} // namespace

// ============================================================================
// Planning & Helper Functions
// ============================================================================

uint32_t calc_conv2d_out_dim(uint32_t in_size, uint32_t kernel,
                             uint32_t stride, uint32_t pad_before,
                             uint32_t pad_after, uint32_t dilation) {
    const uint32_t eff_k = dilation * (kernel - 1u) + 1u;
    const uint32_t padded = in_size + pad_before + pad_after;
    if (stride == 0 || padded < eff_k) return 0;
    return (padded - eff_k) / stride + 1u;
}

JointAttentionScratchPlan plan_joint_attention_scratch(uint32_t S_q, uint32_t S_kv,
                                                       uint32_t n_kv_heads, uint32_t head_dim,
                                                       bool has_attn_mask) {
    JointAttentionScratchPlan p;
    const uint32_t b_kv = (head_dim > 256u) ? 32u : 64u;
    p.b_kv = b_kv;
    p.s_kv_pad = align_up(std::max<uint32_t>(1u, S_kv), b_kv);
    p.k_scratch_bytes = align_up_sz(static_cast<size_t>(n_kv_heads) * p.s_kv_pad * head_dim * 2ULL, 4096u);
    p.v_scratch_bytes = p.k_scratch_bytes;
    p.tail_mask_bytes = align_up_sz(static_cast<size_t>(b_kv) * sizeof(float), 256u);
    p.attn_mask_bytes = has_attn_mask
                            ? align_up_sz(static_cast<size_t>(S_q) * p.s_kv_pad * sizeof(float), 256u)
                            : 0ULL;
    return p;
}

Conv2dScratchPlan plan_conv2d_scratch(const Conv2dConfig& cfg) {
    Conv2dScratchPlan p;
    p.OH = calc_conv2d_out_dim(cfg.IH, cfg.KH, cfg.stride_h, cfg.pad_top, cfg.pad_bottom, cfg.dil_h);
    p.OW = calc_conv2d_out_dim(cfg.IW, cfg.KW, cfg.stride_w, cfg.pad_left, cfg.pad_right, cfg.dil_w);
    p.k_raw = cfg.KH * cfg.KW * cfg.IC;
    const uint32_t k_align = cfg.is_quantized ? std::max<uint32_t>(32u, cfg.group_size) : 16u;
    p.k_pad = (cfg.k_pad > 0u) ? align_up(std::max(cfg.k_pad, p.k_raw), k_align)
                               : align_up(p.k_raw, k_align);
    p.oc_pad = (cfg.oc_pad > 0u) ? align_up(std::max(cfg.oc_pad, cfg.OC), 16u)
                                 : align_up(cfg.OC, 16u);
    p.skip_im2col = (cfg.KH == 1u && cfg.KW == 1u &&
                     cfg.stride_h == 1u && cfg.stride_w == 1u &&
                     cfg.pad_top == 0u && cfg.pad_bottom == 0u &&
                     cfg.pad_left == 0u && cfg.pad_right == 0u &&
                     p.k_pad == cfg.IC);
    p.use_direct_3x3 = (!cfg.is_quantized && cfg.input_is_nchw &&
                        cfg.KH == 3u && cfg.KW == 3u &&
                        cfg.stride_h == 1u && cfg.stride_w == 1u &&
                        cfg.pad_top == 1u && cfg.pad_bottom == 1u &&
                        cfg.pad_left == 1u && cfg.pad_right == 1u &&
                        cfg.dil_h == 1u && cfg.dil_w == 1u &&
                        (cfg.IC % 16u) == 0 &&
                        (cfg.IW % kNpuNum) == 0 && cfg.IH >= 4u && cfg.IW >= kNpuNum &&
                        p.k_pad == 9u * cfg.IC && p.oc_pad == align_up(cfg.OC, 16u));
    const uint32_t max_pix = std::max<uint32_t>(cfg.max_tile_pixels, std::max<uint32_t>(1u, p.OW));
    p.tile_oh = (p.OW > 0u) ? std::max<uint32_t>(1u, std::min<uint32_t>(p.OH, max_pix / p.OW)) : 0u;

    const uint32_t ic_nhwc = (p.skip_im2col) ? p.k_pad : cfg.IC;
    if (p.use_direct_3x3) {
        p.nhwc_in_bytes = align_up_sz(static_cast<size_t>(cfg.N) * (cfg.IH + 2u) * (cfg.IW + 2u) * cfg.IC * 2ULL, 4096u);
        p.im2col_bytes = 0ULL;
    } else {
        p.nhwc_in_bytes = cfg.input_is_nchw
                              ? align_up_sz(static_cast<size_t>(cfg.N) * cfg.IH * cfg.IW * ic_nhwc * 2ULL, 4096u)
                              : 0ULL;
        p.im2col_bytes = p.skip_im2col
                             ? 0ULL
                             : align_up_sz(static_cast<size_t>(p.tile_oh) * p.OW * p.k_pad * 2ULL, 4096u);
    }
    p.nhwc_out_bytes = (cfg.output_is_nchw || p.oc_pad != cfg.OC)
                           ? align_up_sz(static_cast<size_t>(cfg.N) * p.OH * p.OW * p.oc_pad * 2ULL, 4096u)
                           : 0ULL;
    p.total_scratch_bytes = p.nhwc_in_bytes + p.im2col_bytes + p.nhwc_out_bytes;
    return p;
}

void repack_conv2d_weight_f32_to_bf16(const float* src_ggml,
                                      uint32_t KW, uint32_t KH, uint32_t IC, uint32_t OC,
                                      uint32_t k_pad, uint32_t oc_pad,
                                      std::vector<uint16_t>& out_bf16) {
    out_bf16.assign(static_cast<size_t>(oc_pad) * k_pad, 0u);
    for (uint32_t oc = 0; oc < OC; ++oc) {
        uint16_t* dst_row = out_bf16.data() + static_cast<size_t>(oc) * k_pad;
        for (uint32_t ky = 0; ky < KH; ++ky) {
            for (uint32_t kx = 0; kx < KW; ++kx) {
                const uint32_t tap = (ky * KW + kx) * IC;
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    const size_t src_idx = (((static_cast<size_t>(oc) * IC + ic) * KH + ky) * KW + kx);
                    dst_row[tap + ic] = f32_to_bf16(src_ggml[src_idx]);
                }
            }
        }
    }
}

void repack_conv2d_weight_bf16_to_bf16(const uint16_t* src_ggml,
                                       uint32_t KW, uint32_t KH, uint32_t IC, uint32_t OC,
                                       uint32_t k_pad, uint32_t oc_pad,
                                       std::vector<uint16_t>& out_bf16) {
    out_bf16.assign(static_cast<size_t>(oc_pad) * k_pad, 0u);
    for (uint32_t oc = 0; oc < OC; ++oc) {
        uint16_t* dst_row = out_bf16.data() + static_cast<size_t>(oc) * k_pad;
        for (uint32_t ky = 0; ky < KH; ++ky) {
            for (uint32_t kx = 0; kx < KW; ++kx) {
                const uint32_t tap = (ky * KW + kx) * IC;
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    const size_t src_idx = (((static_cast<size_t>(oc) * IC + ic) * KH + ky) * KW + kx);
                    dst_row[tap + ic] = src_ggml[src_idx];
                }
            }
        }
    }
}

void fill_upsample_2d_bilinear_weights(uint32_t IH, uint32_t IW,
                                       uint32_t OH, uint32_t OW,
                                       bool align_corners,
                                       std::vector<uint16_t>& out_bh_bf16,
                                       std::vector<uint16_t>& out_bw_bf16) {
    auto fill_1d = [&](uint32_t in_n, uint32_t out_n, std::vector<uint16_t>& dst) {
        dst.assign(static_cast<size_t>(out_n) * in_n, 0u);
        for (uint32_t i = 0; i < out_n; ++i) {
            float src_f = 0.0f;
            if (align_corners) {
                src_f = (out_n > 1u)
                            ? (static_cast<float>(i) * static_cast<float>(in_n - 1u) / static_cast<float>(out_n - 1u))
                            : 0.0f;
            } else {
                const float scale = static_cast<float>(in_n) / static_cast<float>(out_n);
                src_f = (static_cast<float>(i) + 0.5f) * scale - 0.5f;
            }
            src_f = std::max(0.0f, std::min(src_f, static_cast<float>(in_n - 1u)));
            uint32_t i0 = static_cast<uint32_t>(std::floor(src_f));
            uint32_t i1 = std::min(i0 + 1u, in_n - 1u);
            float w1 = src_f - static_cast<float>(i0);
            float w0 = 1.0f - w1;
            if (i0 == i1) {
                dst[static_cast<size_t>(i) * in_n + i0] = f32_to_bf16(1.0f);
            } else {
                dst[static_cast<size_t>(i) * in_n + i0] = f32_to_bf16(w0);
                dst[static_cast<size_t>(i) * in_n + i1] = f32_to_bf16(w1);
            }
        }
    };
    fill_1d(IH, OH, out_bh_bf16);
    fill_1d(IW, OW, out_bw_bf16);
}

void extract_sd_pe_cos_sin(const float* pe_f32, uint32_t S, uint32_t rot_dim_half,
                           std::vector<float>& out_cos, std::vector<float>& out_sin) {
    out_cos.resize(static_cast<size_t>(S) * rot_dim_half);
    out_sin.resize(static_cast<size_t>(S) * rot_dim_half);
    // stable-diffusion.cpp PE layout: [2, 2, rot_dim_half, S]
    // Element [row, col, pair, tok] -> flat index = ((tok * rot_dim_half + pair) * 2 + row) * 2 + col
    //   [0, 0] = cos, [0, 1] = -sin, [1, 0] = sin, [1, 1] = cos
    for (uint32_t s = 0; s < S; ++s) {
        for (uint32_t p = 0; p < rot_dim_half; ++p) {
            const size_t base = (static_cast<size_t>(s) * rot_dim_half + p) * 4u;
            out_cos[static_cast<size_t>(s) * rot_dim_half + p] = pe_f32[base + 0u];
            out_sin[static_cast<size_t>(s) * rot_dim_half + p] = pe_f32[base + 2u];
        }
    }
}

void build_multiaxis_rope_cos_sin(const std::vector<uint32_t>& axes_dims,
                                  const float* pos_ids,
                                  uint32_t S,
                                  float theta,
                                  std::vector<float>& out_cos,
                                  std::vector<float>& out_sin) {
    uint32_t total_pairs = 0;
    for (uint32_t d : axes_dims) total_pairs += d / 2u;
    out_cos.resize(static_cast<size_t>(S) * total_pairs);
    out_sin.resize(static_cast<size_t>(S) * total_pairs);
    const size_t n_axes = axes_dims.size();

    for (uint32_t s = 0; s < S; ++s) {
        uint32_t dst_p = 0;
        for (size_t ax = 0; ax < n_axes; ++ax) {
            const uint32_t dim = axes_dims[ax];
            const uint32_t half = dim / 2u;
            const double pos = static_cast<double>(pos_ids[static_cast<size_t>(s) * n_axes + ax]);
            for (uint32_t i = 0; i < half; ++i) {
                const double inv_freq = 1.0 / std::pow(static_cast<double>(theta),
                                                       static_cast<double>(2u * i) / static_cast<double>(dim));
                const double ang = pos * inv_freq;
                out_cos[static_cast<size_t>(s) * total_pairs + dst_p] = static_cast<float>(std::cos(ang));
                out_sin[static_cast<size_t>(s) * total_pairs + dst_p] = static_cast<float>(std::sin(ang));
                ++dst_p;
            }
        }
    }
}

// ============================================================================
// 1. emit_adaln_zero_4core
// ============================================================================

uint32_t emit_adaln_zero_4core(MultiCoreCmdBuffer& cmd_buf, const AdaLnZeroConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16u) != 0) {
        throw std::invalid_argument("AdaLnZeroConfig: M > 0 and hidden must be multiple of 16");
    }
    if (cfg.dual_mask_mod && cfg.per_token_mod) {
        throw std::invalid_argument("AdaLnZeroConfig: dual_mask_mod and per_token_mod are mutually exclusive");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_balanced(cfg.M, num_cores, m_start, m_len);
    const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    auto calc_lmem = [&](uint32_t tm) -> uint32_t {
        uint32_t used = lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Bf16) +
                        lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Fp32) +
                        lmem_tensor_bytes(tm, 1, TiuPrec::Fp32);
        if (cfg.has_weight) used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
        if (cfg.has_bias && cfg.norm_kind == DiffusionNormKind::LayerNorm) {
            used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
        }
        if (cfg.per_token_mod && (cfg.has_scale || cfg.has_shift)) {
            used += lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Fp32);
            if (!cfg.mod_is_fp32) used += lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Bf16);
        } else {
            if (cfg.has_scale) used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
            if (cfg.has_shift) used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
            if (cfg.dual_mask_mod && (cfg.has_scale || cfg.has_shift)) {
                if (cfg.has_scale) used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
                if (cfg.has_shift) used += lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32);
                used += lmem_tensor_bytes(tm, 1, TiuPrec::Fp32);
                used += lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Fp32);
            }
        }
        used += lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32); // staging row
        return used;
    };

    uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 64u);
    while (tm_cap > 16u && calc_lmem(tm_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (tm_cap > 1u && calc_lmem(tm_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32));
    const uint32_t red  = alloc(lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32));
    const uint32_t stg0 = alloc(lmem_tensor_bytes(1, cfg.hidden, TiuPrec::Fp32));
    const uint32_t g_bc = cfg.has_weight ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t b_bc = (cfg.has_bias && cfg.norm_kind == DiffusionNormKind::LayerNorm)
                              ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t sc_bc = (!cfg.per_token_mod && cfg.has_scale)
                               ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t sh_bc = (!cfg.per_token_mod && cfg.has_shift)
                               ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t sc_d_bc = (cfg.dual_mask_mod && cfg.has_scale)
                                 ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t sh_d_bc = (cfg.dual_mask_mod && cfg.has_shift)
                                 ? alloc(lmem_tensor_bytes(kNpuNum, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t mask_f = (cfg.dual_mask_mod && (cfg.has_scale || cfg.has_shift))
                                ? alloc(lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32)) : 0u;
    const uint32_t mod_f = ((cfg.per_token_mod || cfg.dual_mask_mod) && (cfg.has_scale || cfg.has_shift))
                               ? alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32)) : 0u;
    const uint32_t mod_bf = (cfg.per_token_mod && !cfg.mod_is_fp32 && (cfg.has_scale || cfg.has_shift))
                                ? alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("AdaLnZero LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        if (cfg.has_weight) {
            st.emit_dma_tensor(make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                                           cfg.tag_weight, cfg.offset_weight, stg0),
                               cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
            emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, g_bc, stg0);
        }
        if (cfg.has_bias && cfg.norm_kind == DiffusionNormKind::LayerNorm) {
            st.emit_dma_tensor(make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                                           cfg.tag_bias, cfg.offset_bias, stg0),
                               cfg.bias_role, PatchRole::None, cfg.bias_slot_id ? cfg.bias_slot_id : cfg.patch_slot_id);
            emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, b_bc, stg0);
        }
        auto load_1d_mod = [&](uint8_t tag, uint64_t off, uint32_t dst_f32) {
            if (cfg.mod_is_fp32) {
                st.emit_dma_tensor(make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Fp32,
                                               tag, off, dst_f32));
            } else {
                st.emit_dma_tensor(make_s2l_2d(1, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                               tag, off, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, cfg.hidden, dst_f32, x_bf);
            }
        };
        if (!cfg.per_token_mod && cfg.has_scale) {
            load_1d_mod(cfg.tag_mod, cfg.offset_scale, stg0);
            if (cfg.dual_mask_mod) {
                load_1d_mod(cfg.tag_mod, cfg.offset_scale1, mod_f);
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, 1, cfg.hidden, mod_f, mod_f, stg0);
                emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, sc_d_bc, mod_f);
            }
            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1, cfg.hidden, stg0, stg0, f32_bits(1.0f));
            emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, sc_bc, stg0);
        }
        const uint8_t tag_shift = cfg.tag_shift ? cfg.tag_shift : cfg.tag_mod;
        if (!cfg.per_token_mod && cfg.has_shift) {
            load_1d_mod(tag_shift, cfg.offset_shift, stg0);
            if (cfg.dual_mask_mod) {
                load_1d_mod(tag_shift, cfg.offset_shift1, mod_f);
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, 1, cfg.hidden, mod_f, mod_f, stg0);
                emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, sh_d_bc, mod_f);
            }
            emit_lane_bcast(st, TiuPrec::Fp32, cfg.hidden, sh_bc, stg0);
        }

        const uint32_t mod_stride = (cfg.mod_row_stride > 0u) ? cfg.mod_row_stride : cfg.hidden;
        for (uint32_t lm = 0; lm < m_len[c]; lm += tm_cap) {
            const uint32_t tm = std::min(tm_cap, m_len[c] - lm);
            const uint64_t row_bf_off = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden * 2ULL;
            const uint64_t row_mod_off = static_cast<uint64_t>(m_start[c] + lm) * mod_stride *
                                         (cfg.mod_is_fp32 ? 4ULL : 2ULL);

            st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_input, cfg.offset_input + row_bf_off, x_bf));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, x_f, x_bf);

            if (cfg.norm_kind == DiffusionNormKind::LayerNorm) {
                emit_lmem_layernorm_fp32_opt(st, tm, cfg.hidden, cfg.eps,
                                             x_f, g_bc, b_bc, cfg.has_weight, cfg.has_bias, red);
            } else {
                emit_lmem_rmsnorm_fp32_opt(st, tm, cfg.hidden, cfg.eps,
                                           x_f, g_bc, cfg.has_weight, red);
            }

            if (cfg.dual_mask_mod && (cfg.has_scale || cfg.has_shift)) {
                const uint64_t row_mask_off = static_cast<uint64_t>(m_start[c] + lm) * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, 1, 1, DmaFormat::Fp32,
                                               cfg.tag_mask, cfg.offset_mask + row_mask_off, mask_f));
            }

            if (cfg.has_scale) {
                if (cfg.dual_mask_mod) {
                    emit_ar_bcast_c_and_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, mod_f, sc_d_bc, mask_f);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, mod_f, mod_f, sc_bc);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, x_f, x_f, mod_f);
                } else if (!cfg.per_token_mod) {
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, x_f, x_f, sc_bc);
                } else {
                    if (cfg.mod_is_fp32) {
                        st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, mod_stride, DmaFormat::Fp32,
                                                       cfg.tag_mod, cfg.offset_scale + row_mod_off, mod_f));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, mod_stride, DmaFormat::Bf16,
                                                       cfg.tag_mod, cfg.offset_scale + row_mod_off, mod_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, mod_f, mod_bf);
                    }
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, mod_f, mod_f, f32_bits(1.0f));
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, x_f, x_f, mod_f);
                }
            }

            if (cfg.has_shift) {
                if (cfg.dual_mask_mod) {
                    emit_ar_bcast_c_and_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, mod_f, sh_d_bc, mask_f);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, mod_f, mod_f, sh_bc);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, x_f, x_f, mod_f);
                } else if (!cfg.per_token_mod) {
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, x_f, x_f, sh_bc);
                } else {
                    if (cfg.mod_is_fp32) {
                        st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, mod_stride, DmaFormat::Fp32,
                                                       tag_shift, cfg.offset_shift + row_mod_off, mod_f));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, mod_stride, DmaFormat::Bf16,
                                                       tag_shift, cfg.offset_shift + row_mod_off, mod_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, mod_f, mod_bf);
                    }
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, cfg.hidden, x_f, x_f, mod_f);
                }
            }

            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, x_bf, x_f);
            st.emit_dma_tensor(make_l2s_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           x_bf, cfg.tag_output, cfg.offset_output + row_bf_off));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 2. emit_gated_residual_4core
// ============================================================================

uint32_t emit_gated_residual_4core(MultiCoreCmdBuffer& cmd_buf, const GatedResidualConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16u) != 0) {
        throw std::invalid_argument("GatedResidualConfig: M > 0 and hidden must be multiple of 16");
    }
    if (cfg.dual_mask_gate && cfg.per_token_gate) {
        throw std::invalid_argument("GatedResidualConfig: dual_mask_gate and per_token_gate are mutually exclusive");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_balanced(cfg.M, num_cores, m_start, m_len);
    const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    const uint32_t w_tile = std::min<uint32_t>(cfg.hidden, 1024u);
    auto calc_lmem = [&](uint32_t tm) -> uint32_t {
        uint32_t used = 2u * lmem_tensor_bytes(tm, w_tile, TiuPrec::Bf16) +
                        2u * lmem_tensor_bytes(tm, w_tile, TiuPrec::Fp32);
        if (cfg.dual_mask_gate) {
            used += lmem_tensor_bytes(1, w_tile, TiuPrec::Fp32) +
                    2u * lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Fp32) +
                    lmem_tensor_bytes(tm, 1, TiuPrec::Fp32) +
                    lmem_tensor_bytes(tm, w_tile, TiuPrec::Fp32);
            if (cfg.apply_tanh) used += 4u * lmem_tensor_bytes(tm, w_tile, TiuPrec::Fp32);
        } else if (!cfg.per_token_gate) {
            used += lmem_tensor_bytes(1, w_tile, TiuPrec::Fp32) +
                    lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Fp32);
            if (cfg.apply_tanh) used += 4u * lmem_tensor_bytes(1, w_tile, TiuPrec::Fp32);
        } else {
            used += lmem_tensor_bytes(tm, w_tile, TiuPrec::Fp32);
            if (!cfg.gate_is_fp32) used += lmem_tensor_bytes(tm, w_tile, TiuPrec::Bf16);
            if (cfg.apply_tanh) used += 4u * lmem_tensor_bytes(tm, w_tile, TiuPrec::Fp32);
        }
        return used;
    };

    uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 64u);
    while (tm_cap > 16u && calc_lmem(tm_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (tm_cap > 1u && calc_lmem(tm_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t res_bf = alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Bf16));
    const uint32_t x_bf   = alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Bf16));
    const uint32_t res_f  = alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Fp32));
    const uint32_t x_f    = alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Fp32));
    const uint32_t g0     = !cfg.per_token_gate ? alloc(lmem_tensor_bytes(1, w_tile, TiuPrec::Fp32)) : 0u;
    const uint32_t g_bc   = !cfg.per_token_gate ? alloc(lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Fp32)) : 0u;
    const uint32_t g_d_bc = cfg.dual_mask_gate ? alloc(lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Fp32)) : 0u;
    const uint32_t mask_f = cfg.dual_mask_gate ? alloc(lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32)) : 0u;
    const uint32_t g_tok  = (cfg.per_token_gate || cfg.dual_mask_gate)
                                ? alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Fp32)) : 0u;
    const uint32_t g_bf   = (cfg.per_token_gate && !cfg.gate_is_fp32)
                                ? alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Bf16)) : 0u;
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0;
    if (cfg.apply_tanh) {
        const uint32_t tc = (cfg.per_token_gate || cfg.dual_mask_gate) ? tm_cap : 1u;
        t0 = alloc(lmem_tensor_bytes(tc, w_tile, TiuPrec::Fp32));
        t1 = alloc(lmem_tensor_bytes(tc, w_tile, TiuPrec::Fp32));
        t2 = alloc(lmem_tensor_bytes(tc, w_tile, TiuPrec::Fp32));
        t3 = alloc(lmem_tensor_bytes(tc, w_tile, TiuPrec::Fp32));
    }
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("GatedResidual LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t cw = 0; cw < cfg.hidden; cw += w_tile) {
            const uint32_t tw = std::min(w_tile, cfg.hidden - cw);
            if (!cfg.per_token_gate) {
                const uint64_t g_off = static_cast<uint64_t>(cw) * (cfg.gate_is_fp32 ? 4ULL : 2ULL);
                auto load_1d_g = [&](uint64_t base_off, uint32_t dst_f32) {
                    if (cfg.gate_is_fp32) {
                        st.emit_dma_tensor(make_s2l_2d(1, tw, cfg.hidden, DmaFormat::Fp32,
                                                       cfg.tag_gate, base_off + g_off, dst_f32));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(1, tw, cfg.hidden, DmaFormat::Bf16,
                                                       cfg.tag_gate, base_off + g_off, x_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, tw, dst_f32, x_bf);
                    }
                };
                load_1d_g(cfg.offset_gate, g0);
                if (cfg.dual_mask_gate) {
                    load_1d_g(cfg.offset_gate1, g_tok);
                    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, 1, tw, g_tok, g_tok, g0);
                    emit_lane_bcast(st, TiuPrec::Fp32, tw, g_d_bc, g_tok);
                } else if (cfg.apply_tanh) {
                    emit_lmem_fp32_tanh(st, 1, tw, g0, g0, t0, t1, t2, t3);
                }
                emit_lane_bcast(st, TiuPrec::Fp32, tw, g_bc, g0);
            }

            for (uint32_t lm = 0; lm < m_len[c]; lm += tm_cap) {
                const uint32_t tm = std::min(tm_cap, m_len[c] - lm);
                const uint64_t off_elem = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden + cw;
                const uint64_t off_bf = off_elem * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.hidden, DmaFormat::Bf16,
                                               cfg.tag_residual, cfg.offset_residual + off_bf, res_bf));
                st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.hidden, DmaFormat::Bf16,
                                               cfg.tag_x, cfg.offset_x + off_bf, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, res_f, res_bf);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, x_f, x_bf);

                if (cfg.dual_mask_gate) {
                    const uint64_t row_mask_off = static_cast<uint64_t>(m_start[c] + lm) * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, 1, 1, DmaFormat::Fp32,
                                                   cfg.tag_mask, cfg.offset_mask + row_mask_off, mask_f));
                    emit_ar_bcast_c_and_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, g_tok, g_d_bc, mask_f);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, g_tok, g_tok, g_bc);
                    if (cfg.apply_tanh) {
                        emit_lmem_fp32_tanh(st, tm, tw, g_tok, g_tok, t0, t1, t2, t3);
                    }
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, x_f, x_f, g_tok);
                } else if (!cfg.per_token_gate) {
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, x_f, x_f, g_bc);
                } else {
                    const uint32_t g_stride = (cfg.gate_row_stride > 0u) ? cfg.gate_row_stride : cfg.hidden;
                    const uint64_t off_g = (static_cast<uint64_t>(m_start[c] + lm) * g_stride + cw) *
                                           (cfg.gate_is_fp32 ? 4ULL : 2ULL);
                    if (cfg.gate_is_fp32) {
                        st.emit_dma_tensor(make_s2l_2d(tm, tw, g_stride, DmaFormat::Fp32,
                                                       cfg.tag_gate, cfg.offset_gate + off_g, g_tok));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(tm, tw, g_stride, DmaFormat::Bf16,
                                                       cfg.tag_gate, cfg.offset_gate + off_g, g_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, g_tok, g_bf);
                    }
                    if (cfg.apply_tanh) {
                        emit_lmem_fp32_tanh(st, tm, tw, g_tok, g_tok, t0, t1, t2, t3);
                    }
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, x_f, x_f, g_tok);
                }

                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tw, res_f, res_f, x_f);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, res_bf, res_f);
                st.emit_dma_tensor(make_l2s_2d(tm, tw, cfg.hidden, DmaFormat::Bf16,
                                               res_bf, cfg.tag_output, cfg.offset_output + off_bf));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 3. emit_multiaxis_rope_4core
// ============================================================================

uint32_t emit_multiaxis_rope_4core(MultiCoreCmdBuffer& cmd_buf, const MultiAxisRopeConfig& cfg) {
    const uint32_t D = cfg.head_dim;
    const uint32_t R = (cfg.rot_dim > 0u) ? cfg.rot_dim : D;
    if (cfg.S == 0 || cfg.n_heads == 0 || D == 0 || (D % 8u) != 0 || R == 0 || R > D || (R % 2u) != 0) {
        throw std::invalid_argument("MultiAxisRopeConfig: invalid dimensions");
    }
    const uint32_t half = R / 2u;
    const uint32_t stride = (cfg.row_stride_elems > 0u) ? cfg.row_stride_elems : (cfg.n_heads * D);
    const uint8_t out_tag = (cfg.tag_out != 0u) ? cfg.tag_out : cfg.tag_act;
    const uint32_t num_cores = cmd_buf.num_cores();

    uint32_t s_start[kCoreNum] = {0}, s_len[kCoreNum] = {0};
    partition_balanced(cfg.S, num_cores, s_start, s_len);
    const uint32_t max_s = *std::max_element(s_len, s_len + num_cores);

    const bool neox_in_lmem = (!cfg.interleaved);
    auto calc_lmem = [&](uint32_t ts) -> uint32_t {
        return lmem_tensor_bytes(ts, D, TiuPrec::Bf16) +
               2u * lmem_tensor_bytes(ts, D, TiuPrec::Fp32) +
               4u * lmem_tensor_bytes(ts, half, TiuPrec::Fp32);
    };
    uint32_t ts_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_s), 128u);
    while (ts_cap > 16u && calc_lmem(ts_cap) > kLaneSize) {
        ts_cap = std::max<uint32_t>(16u, ts_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(ts_cap, D, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_tensor_bytes(ts_cap, D, TiuPrec::Fp32));
    const uint32_t y_f  = alloc(lmem_tensor_bytes(ts_cap, D, TiuPrec::Fp32));
    const uint32_t cos_l = alloc(lmem_tensor_bytes(ts_cap, half, TiuPrec::Fp32));
    const uint32_t sin_l = alloc(lmem_tensor_bytes(ts_cap, half, TiuPrec::Fp32));
    const uint32_t t0    = alloc(lmem_tensor_bytes(ts_cap, half, TiuPrec::Fp32));
    const uint32_t t1    = alloc(lmem_tensor_bytes(ts_cap, half, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("MultiAxisRope LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (s_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t ls = 0; ls < s_len[c]; ls += ts_cap) {
            const uint32_t ts = std::min(ts_cap, s_len[c] - ls);
            const uint32_t s0 = s_start[c] + ls;
            const uint64_t cs_off = static_cast<uint64_t>(s0) * half * 4ULL;
            st.emit_dma_tensor(make_s2l_2d(ts, half, half, DmaFormat::Fp32, cfg.tag_rope, cfg.offset_cos + cs_off, cos_l));
            st.emit_dma_tensor(make_s2l_2d(ts, half, half, DmaFormat::Fp32, cfg.tag_rope, cfg.offset_sin + cs_off, sin_l));

            for (uint32_t h = 0; h < cfg.n_heads; ++h) {
                const uint64_t base_off = (static_cast<uint64_t>(s0) * stride + static_cast<uint64_t>(h) * D) * 2ULL;
                if (cfg.interleaved || neox_in_lmem) {
                    st.emit_dma_tensor(make_s2l_2d(ts, D, stride, DmaFormat::Bf16, cfg.tag_act, cfg.offset_in + base_off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ts, D, x_f, x_bf);
                    if (cfg.interleaved) {
                        emit_lmem_interleaved_rope_fp32(st, ts, D, R, x_f, y_f, cos_l, sin_l, t0, t1);
                    } else {
                        emit_lmem_neox_half_rope_fp32(st, ts, D, R, x_f, y_f, cos_l, sin_l, t0, t1);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, ts, D, x_bf, y_f);
                    st.emit_dma_tensor(make_l2s_2d(ts, D, stride, DmaFormat::Bf16, x_bf, out_tag, cfg.offset_out + base_off));
                } else {
                    // Non-EU-aligned NeoX half-split fallback via split DMA halves
                    st.emit_dma_tensor(make_s2l_2d(ts, half, stride, DmaFormat::Bf16, cfg.tag_act, cfg.offset_in + base_off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ts, half, x_f, x_bf);
                    st.emit_dma_tensor(make_s2l_2d(ts, half, stride, DmaFormat::Bf16, cfg.tag_act,
                                                   cfg.offset_in + base_off + static_cast<uint64_t>(half) * 2ULL, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ts, half, y_f, x_bf);

                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, ts, half, t0, x_f, cos_l);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, ts, half, t1, y_f, sin_l);
                    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, ts, half, t0, t0, t1);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, ts, half, x_bf, t0);
                    st.emit_dma_tensor(make_l2s_2d(ts, half, stride, DmaFormat::Bf16, x_bf, out_tag, cfg.offset_out + base_off));

                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, ts, half, t0, y_f, cos_l);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, ts, half, t1, x_f, sin_l);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, ts, half, t0, t0, t1);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, ts, half, x_bf, t0);
                    st.emit_dma_tensor(make_l2s_2d(ts, half, stride, DmaFormat::Bf16, x_bf, out_tag,
                                                   cfg.offset_out + base_off + static_cast<uint64_t>(half) * 2ULL));
                    if (R < D && (cfg.offset_in != cfg.offset_out || out_tag != cfg.tag_act)) {
                        const uint32_t tail = D - R;
                        st.emit_dma_tensor(make_s2l_2d(ts, tail, stride, DmaFormat::Bf16, cfg.tag_act,
                                                       cfg.offset_in + base_off + static_cast<uint64_t>(R) * 2ULL, x_bf));
                        st.emit_dma_tensor(make_l2s_2d(ts, tail, stride, DmaFormat::Bf16, x_bf, out_tag,
                                                       cfg.offset_out + base_off + static_cast<uint64_t>(R) * 2ULL));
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
// 4. emit_joint_attention_4core
// ============================================================================

uint32_t emit_joint_attention_4core(MultiCoreCmdBuffer& cmd_buf, const JointAttentionConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t S_q = cfg.S_q;
    const uint32_t S_kv = cfg.S_kv;
    const uint32_t n_heads = cfg.n_heads;
    const uint32_t n_kv_heads = (cfg.n_kv_heads > 0u) ? cfg.n_kv_heads : n_heads;
    const uint32_t D = cfg.head_dim;
    const uint32_t R = (cfg.rot_dim > 0u) ? cfg.rot_dim : D;

    if (S_q == 0 || S_kv == 0 || n_heads == 0 || n_kv_heads == 0 ||
        (n_heads % n_kv_heads) != 0 || D == 0 || (D % 8u) != 0 ||
        (cfg.apply_rope && (R == 0 || R > D || (R % 2u) != 0))) {
        throw std::invalid_argument("JointAttentionConfig: invalid dimensions");
    }

    const uint32_t half_R = R / 2u;
    const uint32_t q_h_stride = cfg.q_head_stride ? cfg.q_head_stride : D;
    const uint32_t k_h_stride = cfg.k_head_stride ? cfg.k_head_stride : D;
    const uint32_t v_h_stride = cfg.v_head_stride ? cfg.v_head_stride : D;
    const uint32_t q_stride = cfg.q_row_stride ? cfg.q_row_stride : (n_heads * q_h_stride);
    const uint32_t k_stride = cfg.k_row_stride ? cfg.k_row_stride : (n_kv_heads * k_h_stride);
    const uint32_t v_stride = cfg.v_row_stride ? cfg.v_row_stride : (n_kv_heads * v_h_stride);
    const uint32_t out_stride = cfg.out_row_stride ? cfg.out_row_stride : (n_heads * D);
    const bool qk_norm_weighted = cfg.has_qk_norm && cfg.has_qk_norm_weight;
    const float attn_scale = (cfg.attn_scale > 0.0f)
                                 ? cfg.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(D)));
    const uint32_t gqa_ratio = n_heads / n_kv_heads;
    const bool explicit_k_rope = (cfg.offset_k_cos != 0 || cfg.offset_k_sin != 0);
    const uint64_t k_cos_base = explicit_k_rope ? cfg.offset_k_cos : cfg.offset_q_cos;
    const uint64_t k_sin_base = explicit_k_rope ? cfg.offset_k_sin : cfg.offset_q_sin;
    const uint8_t tag_q = cfg.tag_q ? cfg.tag_q : cfg.tag_act;
    const uint8_t tag_k = cfg.tag_k ? cfg.tag_k : cfg.tag_act;
    const uint8_t tag_v = cfg.tag_v ? cfg.tag_v : cfg.tag_act;
    const uint8_t tag_out = cfg.tag_out ? cfg.tag_out : cfg.tag_act;
    const uint8_t tag_rope = cfg.tag_rope ? cfg.tag_rope : cfg.tag_dynamic;

    const auto sp = plan_joint_attention_scratch(S_q, S_kv, n_kv_heads, D, cfg.has_attn_mask);
    const uint32_t S_pad = sp.s_kv_pad;
    const uint32_t B_kv = sp.b_kv;
    const uint32_t num_kv_blocks = S_pad / B_kv;
    const bool has_tail_pad = (S_pad > S_kv);
    const uint64_t kv_head_stride_bytes = static_cast<uint64_t>(S_pad) * D * 2ULL;

    const bool shard_by_query = (n_heads < num_cores);
    const bool need_mid_barrier = (num_cores > 1u) && (shard_by_query || (n_kv_heads != n_heads));
    const uint16_t mid_msg_id = static_cast<uint16_t>(cfg.barrier_msg_id + 1u);

    auto calc_lmem = [&](uint32_t bq) -> uint32_t {
        uint32_t used = 0;
        auto add = [&](uint32_t sz) { used += align64(sz); };
        if (qk_norm_weighted) {
            add(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
            add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
            add(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
            add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32));
        }
        if (cfg.apply_rope) {
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32));
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32));
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32));
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32));
        }
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
        add(2u * lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));
        add(2u * lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Bf16));
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));
        add(3u * lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));
        if (cfg.has_attn_mask) {
            add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));
        }
        add(lmem_tensor_bytes(1, B_kv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));
        add(9u * lmem_tensor_bytes(bq, 1, TiuPrec::Fp32));
        return used;
    };

    uint32_t B_q = std::min<uint32_t>(std::max(S_q, S_kv), 64u);
    while (B_q > 16u && calc_lmem(B_q) > kLaneSize) {
        B_q = std::max<uint32_t>(16u, B_q / 2u);
    }
    while (B_q > 1u && calc_lmem(B_q) > kLaneSize) {
        B_q = std::max<uint32_t>(1u, B_q / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t qnw0_addr = qk_norm_weighted ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t qnw_bc_addr = qk_norm_weighted ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t knw0_addr = qk_norm_weighted ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t knw_bc_addr = qk_norm_weighted ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t cos_addr = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;
    const uint32_t sin_addr = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;
    const uint32_t rope_t0 = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;
    const uint32_t rope_t1 = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;

    const uint32_t qk_bf = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t qk_f32 = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t qk_rot = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t k_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t v_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };

    const uint32_t s_bf = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Bf16));
    const uint32_t s_f32 = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t p_f32 = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t0 = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t1 = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t2 = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t amask_l = cfg.has_attn_mask ? alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32)) : 0u;
    const uint32_t tmask0 = alloc(lmem_tensor_bytes(1, B_kv, TiuPrec::Fp32));
    const uint32_t tmask_bc = alloc(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32));

    const uint32_t o_acc = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t pv_bf = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t pv_f32 = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));

    const uint32_t col_sz = lmem_tensor_bytes(B_q, 1, TiuPrec::Fp32);
    const uint32_t m_prev = alloc(col_sz);
    const uint32_t l_prev = alloc(col_sz);
    const uint32_t m_blk = alloc(col_sz);
    const uint32_t m_new = alloc(col_sz);
    const uint32_t alpha = alloc(col_sz);
    const uint32_t l_blk = alloc(col_sz);
    const uint32_t col_t0 = alloc(col_sz);
    const uint32_t col_t1 = alloc(col_sz);
    const uint32_t col_t2 = alloc(col_sz);

    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("JointAttention LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    auto emit_prep_kv_range = [&](CoreCmdStream& st, uint32_t kvh, uint32_t kv_s0, uint32_t kv_s_end, bool do_tail_zero) {
        const uint64_t head_kv_off = static_cast<uint64_t>(kvh) * kv_head_stride_bytes;
        for (uint32_t m_off = kv_s0; m_off < kv_s_end; m_off += B_q) {
            const uint32_t tm = std::min(B_q, kv_s_end - m_off);
            const uint64_t k_in_off = (static_cast<uint64_t>(m_off) * k_stride + static_cast<uint64_t>(kvh) * k_h_stride) * 2ULL;
            const uint64_t v_in_off = (static_cast<uint64_t>(m_off) * v_stride + static_cast<uint64_t>(kvh) * v_h_stride) * 2ULL;
            const uint64_t kv_dst_off = head_kv_off + static_cast<uint64_t>(m_off) * D * 2ULL;

            // V -> V_scratch
            st.emit_dma_tensor(make_s2l_2d(tm, D, v_stride, DmaFormat::Bf16, tag_v, cfg.offset_v + v_in_off, qk_bf));
            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16, qk_bf, cfg.tag_act, cfg.offset_v_scratch + kv_dst_off));

            // K -> optional K-Norm -> optional RoPE -> K_scratch
            st.emit_dma_tensor(make_s2l_2d(tm, D, k_stride, DmaFormat::Bf16, tag_k, cfg.offset_k + k_in_off, qk_bf));
            if (cfg.has_qk_norm || cfg.apply_rope) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32, qk_bf);
                if (cfg.has_qk_norm) {
                    emit_lmem_rmsnorm_fp32_opt(st, tm, D, cfg.qk_norm_eps, qk_f32, knw_bc_addr, qk_norm_weighted, m_blk);
                }
                if (cfg.apply_rope) {
                    const uint64_t cs_off = static_cast<uint64_t>(m_off) * half_R * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32, tag_rope, k_cos_base + cs_off, cos_addr));
                    st.emit_dma_tensor(make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32, tag_rope, k_sin_base + cs_off, sin_addr));
                    if (cfg.rope_interleaved) {
                        emit_lmem_interleaved_rope_fp32(st, tm, D, R, qk_f32, qk_rot, cos_addr, sin_addr, rope_t0, rope_t1);
                    } else {
                        emit_lmem_neox_half_rope_fp32(st, tm, D, R, qk_f32, qk_rot, cos_addr, sin_addr, rope_t0, rope_t1);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf, qk_rot);
                } else {
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf, qk_f32);
                }
            }
            st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16, qk_bf, cfg.tag_act, cfg.offset_k_scratch + kv_dst_off));
        }

        if (do_tail_zero && has_tail_pad) {
            const uint32_t tail_rows = S_pad - S_kv;
            const uint32_t zero_w_f32 = D / 2u;
            for (uint32_t r_off = 0; r_off < tail_rows; r_off += B_q) {
                const uint32_t zr = std::min(B_q, tail_rows - r_off);
                const uint64_t dst_off = head_kv_off + static_cast<uint64_t>(S_kv + r_off) * D * 2ULL;
                emit_ar_zero_f32(st, zr, zero_w_f32, qk_bf);
                st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16, qk_bf, cfg.tag_act, cfg.offset_k_scratch + dst_off));
                st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16, qk_bf, cfg.tag_act, cfg.offset_v_scratch + dst_off));
            }
        }
    };

    auto emit_attend_range = [&](CoreCmdStream& st, uint32_t qh, uint32_t q_s0, uint32_t q_s_end) {
        const uint32_t kvh = qh / gqa_ratio;
        const uint64_t head_kv_off = static_cast<uint64_t>(kvh) * kv_head_stride_bytes;

        for (uint32_t q_off = q_s0; q_off < q_s_end; q_off += B_q) {
            const uint32_t cur_bq = std::min(B_q, q_s_end - q_off);
            const uint64_t q_in_off = (static_cast<uint64_t>(q_off) * q_stride + static_cast<uint64_t>(qh) * q_h_stride) * 2ULL;
            const uint64_t out_off = (static_cast<uint64_t>(q_off) * out_stride + static_cast<uint64_t>(qh) * D) * 2ULL;

            st.emit_dma_tensor(make_s2l_2d(cur_bq, D, q_stride, DmaFormat::Bf16, tag_q, cfg.offset_q + q_in_off, qk_bf));
            if (cfg.has_qk_norm || cfg.apply_rope) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, qk_f32, qk_bf);
                if (cfg.has_qk_norm) {
                    emit_lmem_rmsnorm_fp32_opt(st, cur_bq, D, cfg.qk_norm_eps, qk_f32, qnw_bc_addr, qk_norm_weighted, m_blk);
                }
                if (cfg.apply_rope) {
                    const uint64_t cs_off = static_cast<uint64_t>(q_off) * half_R * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(cur_bq, half_R, half_R, DmaFormat::Fp32, tag_rope, cfg.offset_q_cos + cs_off, cos_addr));
                    st.emit_dma_tensor(make_s2l_2d(cur_bq, half_R, half_R, DmaFormat::Fp32, tag_rope, cfg.offset_q_sin + cs_off, sin_addr));
                    if (cfg.rope_interleaved) {
                        emit_lmem_interleaved_rope_fp32(st, cur_bq, D, R, qk_f32, qk_rot, cos_addr, sin_addr, rope_t0, rope_t1);
                    } else {
                        emit_lmem_neox_half_rope_fp32(st, cur_bq, D, R, qk_f32, qk_rot, cos_addr, sin_addr, rope_t0, rope_t1);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qk_bf, qk_rot);
                } else {
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qk_bf, qk_f32);
                }
            }

            auto load_kv_blk = [&](uint32_t blk) {
                const uint32_t slot = blk & 1u;
                const uint64_t kv_blk_off = head_kv_off + static_cast<uint64_t>(blk * B_kv) * D * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16, cfg.tag_act, cfg.offset_k_scratch + kv_blk_off, k_blk_bf[slot]));
                st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16, cfg.tag_act, cfg.offset_v_scratch + kv_blk_off, v_blk_bf[slot]));
            };

            load_kv_blk(0);
            for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
                const uint32_t slot = blk & 1u;
                if (cfg.has_attn_mask) {
                    const uint64_t m_off = static_cast<uint64_t>(qh) * cfg.attn_mask_head_stride +
                                           (static_cast<uint64_t>(q_off) * S_pad + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(cur_bq, B_kv, S_pad, DmaFormat::Fp32,
                                                   cfg.tag_dynamic, cfg.offset_attn_mask + m_off, amask_l));
                }

                st.parallel_begin();
                if (blk + 1u < num_kv_blocks) {
                    load_kv_blk(blk + 1u);
                }

                st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, B_kv, B_kv, D,
                                     qk_bf, k_blk_bf[slot], s_f32, TiuPrec::Fp32));
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, B_kv, s_f32, s_f32, f32_bits(attn_scale));
                if (cfg.has_attn_mask) {
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv, s_f32, s_f32, amask_l);
                }
                if (has_tail_pad && blk + 1u == num_kv_blocks) {
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv, s_f32, s_f32, tmask_bc);
                }

                const uint32_t prev_max = (blk & 1u) ? m_new : m_prev;
                const uint32_t next_max = (blk & 1u) ? m_prev : m_new;
                const uint32_t block_max = blk ? m_blk : next_max;
                emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, B_kv, block_max, s_f32);

                if (blk == 0) {
                    emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv, s_f32, s_f32, block_max);
                    emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32, p_f32, exp_t0, exp_t1, exp_t2);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv, l_prev, p_f32);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf, p_f32);
                    st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                         s_bf, v_blk_bf[slot], o_acc, TiuPrec::Fp32));
                } else {
                    emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1, next_max, prev_max, m_blk);
                    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1, alpha, prev_max, next_max);
                    emit_lmem_fp32_exp(st, cur_bq, 1, alpha, alpha, col_t0, col_t1, col_t2);
                    emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv, s_f32, s_f32, next_max);
                    emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32, p_f32, exp_t0, exp_t1, exp_t2);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv, l_blk, p_f32);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1, l_prev, l_prev, alpha);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1, l_prev, l_prev, l_blk);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D, o_acc, o_acc, alpha);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf, p_f32);
                    st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                         s_bf, v_blk_bf[slot], pv_f32, TiuPrec::Fp32));
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D, o_acc, o_acc, pv_f32);
                }
                st.parallel_end();
            }

            emit_rcp_pos_fp32(st, cur_bq, 1, alpha, l_prev);
            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D, o_acc, o_acc, alpha);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, pv_bf, o_acc);
            st.emit_dma_tensor(make_l2s_2d(cur_bq, D, out_stride, DmaFormat::Bf16,
                                           pv_bf, tag_out, cfg.offset_out + out_off));
        }
    };

    // Preload QK-Norm weights & tail mask on every active core
    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        if (qk_norm_weighted) {
            st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_q_norm_w, qnw0_addr),
                               PatchRole::Weight, PatchRole::None, cfg.slot_q_norm_w);
            emit_lane_bcast(st, TiuPrec::Fp32, D, qnw_bc_addr, qnw0_addr);
            st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_weights, cfg.offset_k_norm_w, knw0_addr),
                               PatchRole::Weight, PatchRole::None, cfg.slot_k_norm_w);
            emit_lane_bcast(st, TiuPrec::Fp32, D, knw_bc_addr, knw0_addr);
        }
        if (has_tail_pad) {
            st.emit_dma_tensor(make_s2l_2d(1, B_kv, B_kv, DmaFormat::Fp32, cfg.tag_dynamic, cfg.offset_tail_mask, tmask0));
            emit_lane_bcast(st, TiuPrec::Fp32, B_kv, tmask_bc, tmask0);
        }
    }

    // Step A: Prepare K_scratch and V_scratch
    if (shard_by_query) {
        uint32_t kv_start[kCoreNum] = {0}, kv_len[kCoreNum] = {0};
        partition_balanced(S_kv, num_cores, kv_start, kv_len);
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t kvh = 0; kvh < n_kv_heads; ++kvh) {
                if (kv_len[c] > 0) {
                    emit_prep_kv_range(st, kvh, kv_start[c], kv_start[c] + kv_len[c], c == 0u);
                } else if (c == 0u && has_tail_pad) {
                    emit_prep_kv_range(st, kvh, 0, 0, true);
                }
            }
        }
    } else {
        uint32_t kvh_start[kCoreNum] = {0}, kvh_len[kCoreNum] = {0};
        partition_balanced(n_kv_heads, num_cores, kvh_start, kvh_len);
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t lh = 0; lh < kvh_len[c]; ++lh) {
                emit_prep_kv_range(st, kvh_start[c] + lh, 0, S_kv, true);
            }
        }
    }

    if (need_mid_barrier) {
        cmd_buf.emit_all_cores_barrier(mid_msg_id);
    }

    // Step B: Online FlashAttention across query heads / query rows
    if (shard_by_query) {
        uint32_t q_start[kCoreNum] = {0}, q_len[kCoreNum] = {0};
        partition_balanced(S_q, num_cores, q_start, q_len);
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (q_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            for (uint32_t qh = 0; qh < n_heads; ++qh) {
                emit_attend_range(st, qh, q_start[c], q_start[c] + q_len[c]);
            }
        }
    } else {
        uint32_t qh_start[kCoreNum] = {0}, qh_len[kCoreNum] = {0};
        partition_balanced(n_heads, num_cores, qh_start, qh_len);
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t lh = 0; lh < qh_len[c]; ++lh) {
                emit_attend_range(st, qh_start[c] + lh, 0, S_q);
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 5. emit_groupnorm_2d_4core (NCHW [N, C, H, W] BF16 + optional Affine + SiLU/GELU)
// ============================================================================

uint32_t emit_groupnorm_2d_4core(MultiCoreCmdBuffer& cmd_buf, const GroupNorm2dConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.H == 0 || cfg.W == 0 ||
        cfg.num_groups == 0 || (cfg.C % cfg.num_groups) != 0) {
        throw std::invalid_argument("GroupNorm2dConfig: invalid dimensions or C % num_groups != 0");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t cpg = cfg.C / cfg.num_groups;
    const uint32_t HW = cfg.H * cfg.W;
    const uint32_t group_elems = cpg * HW;
    const uint32_t total_groups = cfg.N * cfg.num_groups;

    uint32_t g_start[kCoreNum] = {0}, g_len[kCoreNum] = {0};
    partition_balanced(total_groups, num_cores, g_start, g_len);

    // Spatial chunk width per LMEM lane (up to 16 lanes in parallel per pass).
    // Widen up to 4096 (8x smaller command buffers) and double-buffer x_bf/out_bf for TIU||GDMA overlap!
    const uint32_t w_chunk = std::min<uint32_t>(HW, 4096u);
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf[2]   = {alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Bf16)),
                                alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Bf16))};
    const uint32_t out_bf[2] = {alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Bf16)),
                                alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Bf16))};
    const uint32_t x_f       = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
    const uint32_t acc_s  = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));
    const uint32_t acc_sq = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));
    const uint32_t red_s  = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));
    const uint32_t red_sq = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));
    const uint32_t s16    = alloc(lmem_tensor_bytes(1, kNpuNum, TiuPrec::Fp32));
    const uint32_t mean_s = alloc(lmem_tensor_bytes(1, 1, TiuPrec::Fp32));
    const uint32_t var_s  = alloc(lmem_tensor_bytes(1, 1, TiuPrec::Fp32));
    const uint32_t istd_s = alloc(lmem_tensor_bytes(1, 1, TiuPrec::Fp32));
    const uint32_t sc0    = alloc(lmem_tensor_bytes(1, 1, TiuPrec::Fp32));
    const uint32_t bi0    = alloc(lmem_tensor_bytes(1, 1, TiuPrec::Fp32));
    const uint32_t sc_bc  = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));
    const uint32_t bi_bc  = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    if (cfg.post_act == DiffusionActKind::Silu) {
        t0 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
        t1 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
        t2 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
        t3 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
        t4 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
    } else if (cfg.post_act == DiffusionActKind::GeluTanh) {
        t0 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
        t1 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
        t2 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
        t3 = alloc(lmem_tensor_bytes(kNpuNum, w_chunk, TiuPrec::Fp32));
    }
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("GroupNorm2d LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    const uint32_t full_chunks = HW / w_chunk;
    const uint32_t rem_w = HW % w_chunk;
    const float inv_group = 1.0f / static_cast<float>(group_elems);

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (g_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);

        for (uint32_t gi = 0; gi < g_len[core]; ++gi) {
            const uint32_t global_g = g_start[core] + gi;
            const uint32_t n_idx = global_g / cfg.num_groups;
            const uint32_t g_idx = global_g % cfg.num_groups;
            const uint32_t c_base = g_idx * cpg;

            // Pass 1: double-buffered FP32 sum and sum-of-squares across cpg * HW elements
            emit_ar_zero_f32(st, kNpuNum, 1, acc_s);
            emit_ar_zero_f32(st, kNpuNum, 1, acc_sq);

            for (uint32_t lc = 0; lc < cpg; ++lc) {
                const uint32_t ch = c_base + lc;
                const uint64_t ch_off = (static_cast<uint64_t>(n_idx) * cfg.C + ch) * HW * 2ULL;

                const uint32_t n_iters = div_up(full_chunks, kNpuNum);
                if (n_iters > 0u) {
                    const uint32_t r0 = std::min<uint32_t>(kNpuNum, full_chunks);
                    st.emit_dma_tensor(make_s2l_2d(r0, w_chunk, w_chunk, DmaFormat::Bf16,
                                                   cfg.tag_input, cfg.offset_input + ch_off, x_bf[0]));
                    for (uint32_t it = 0; it < n_iters; ++it) {
                        const uint32_t ci = it * kNpuNum;
                        const uint32_t r = std::min<uint32_t>(kNpuNum, full_chunks - ci);
                        st.parallel_begin();
                        if (it + 1u < n_iters) {
                            const uint32_t ci_n = (it + 1u) * kNpuNum;
                            const uint32_t r_n = std::min<uint32_t>(kNpuNum, full_chunks - ci_n);
                            const uint64_t off_n = ch_off + static_cast<uint64_t>(ci_n) * w_chunk * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(r_n, w_chunk, w_chunk, DmaFormat::Bf16,
                                                           cfg.tag_input, cfg.offset_input + off_n, x_bf[(it + 1u) & 1u]));
                        }
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, r, w_chunk, x_f, x_bf[it & 1u]);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, r, w_chunk, red_s, x_f);
                        emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, r, w_chunk, red_sq, x_f);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, r, 1, acc_s, acc_s, red_s);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, r, 1, acc_sq, acc_sq, red_sq);
                        st.parallel_end();
                    }
                }
                if (rem_w > 0) {
                    const uint64_t off = ch_off + static_cast<uint64_t>(full_chunks) * w_chunk * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(1, rem_w, rem_w, DmaFormat::Bf16,
                                                   cfg.tag_input, cfg.offset_input + off, x_bf[0]));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, rem_w, x_f, x_bf[0]);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1, rem_w, red_s, x_f);
                    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, 1, rem_w, red_sq, x_f);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1, 1, acc_s, acc_s, red_s);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1, 1, acc_sq, acc_sq, red_sq);
                }
            }

            // Reduce 16 lanes -> scalar mean & inv_std in lane 0
            emit_wc_ts_2d(st, TiuPrec::Fp32, 1, kNpuNum, s16, acc_s);
            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1, kNpuNum, mean_s, s16);
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, mean_s, mean_s, f32_bits(inv_group));

            emit_wc_ts_2d(st, TiuPrec::Fp32, 1, kNpuNum, s16, acc_sq);
            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1, kNpuNum, var_s, s16);
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, var_s, var_s, f32_bits(inv_group));

            // var = max(0.0f, E[x^2] - mean^2)
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, sc0, mean_s, mean_s);
            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, 1, 1, var_s, var_s, sc0);
            emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, 1, 1, var_s, var_s, f32_bits(0.0f));
            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1, 1, var_s, var_s, f32_bits(cfg.eps));
            emit_rsqrt_fp32(st, 1, 1, istd_s, var_s);

            if (!cfg.has_affine) {
                emit_lane_bcast(st, TiuPrec::Fp32, 1, sc_bc, istd_s);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, bi0, mean_s, istd_s);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, bi0, bi0, f32_bits(-1.0f));
                emit_lane_bcast(st, TiuPrec::Fp32, 1, bi_bc, bi0);
            }

            // Pass 2: double-buffered normalize + affine + optional fused SiLU/GELU -> BF16 DDR
            auto emit_norm_tiu = [&](uint32_t r, uint32_t w, uint32_t src_bf_addr, uint32_t dst_bf_addr) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, r, w, x_f, src_bf_addr);
                emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, r, w, x_f, x_f, sc_bc);
                emit_ar_bcast_scalar(st, ArEuType::Add, TiuPrec::Fp32, r, w, x_f, x_f, bi_bc);
                if (cfg.post_act == DiffusionActKind::Silu) {
                    emit_lmem_fp32_silu(st, r, w, x_f, x_f, t4, t0, t1, t2, t3);
                } else if (cfg.post_act == DiffusionActKind::GeluTanh) {
                    emit_lmem_fp32_gelu_tanh(st, r, w, x_f, x_f, t0, t1, t2, t3);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, r, w, dst_bf_addr, x_f);
            };

            for (uint32_t lc = 0; lc < cpg; ++lc) {
                const uint32_t ch = c_base + lc;
                const uint64_t ch_off = (static_cast<uint64_t>(n_idx) * cfg.C + ch) * HW * 2ULL;

                if (cfg.has_affine) {
                    st.emit_dma_tensor(make_s2l_2d(1, 1, 1, DmaFormat::Fp32,
                                                   cfg.tag_weight, cfg.offset_weight + static_cast<uint64_t>(ch) * 4ULL, sc0),
                                       cfg.weight_role, PatchRole::None, cfg.patch_slot_id);
                    st.emit_dma_tensor(make_s2l_2d(1, 1, 1, DmaFormat::Fp32,
                                                   cfg.tag_bias, cfg.offset_bias + static_cast<uint64_t>(ch) * 4ULL, bi0),
                                       cfg.bias_role, PatchRole::None, cfg.bias_slot_id ? cfg.bias_slot_id : cfg.patch_slot_id);
                    // eff_scale = inv_std * gamma[ch]; eff_bias = beta[ch] - mean * eff_scale
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, sc0, istd_s, sc0);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1, 1, var_s, mean_s, sc0);
                    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, 1, 1, bi0, bi0, var_s);
                    emit_lane_bcast(st, TiuPrec::Fp32, 1, sc_bc, sc0);
                    emit_lane_bcast(st, TiuPrec::Fp32, 1, bi_bc, bi0);
                }

                const uint32_t n_iters = div_up(full_chunks, kNpuNum);
                if (n_iters > 0u) {
                    const uint32_t r0 = std::min<uint32_t>(kNpuNum, full_chunks);
                    st.emit_dma_tensor(make_s2l_2d(r0, w_chunk, w_chunk, DmaFormat::Bf16,
                                                   cfg.tag_input, cfg.offset_input + ch_off, x_bf[0]));
                    for (uint32_t it = 0; it < n_iters; ++it) {
                        const uint32_t ci = it * kNpuNum;
                        const uint32_t r = std::min<uint32_t>(kNpuNum, full_chunks - ci);
                        st.parallel_begin();
                        if (it > 0u) {
                            const uint32_t ci_p = (it - 1u) * kNpuNum;
                            const uint32_t r_p = std::min<uint32_t>(kNpuNum, full_chunks - ci_p);
                            const uint64_t off_p = ch_off + static_cast<uint64_t>(ci_p) * w_chunk * 2ULL;
                            st.emit_dma_tensor(make_l2s_2d(r_p, w_chunk, w_chunk, DmaFormat::Bf16,
                                                           out_bf[(it - 1u) & 1u], cfg.tag_output, cfg.offset_output + off_p));
                        }
                        if (it + 1u < n_iters) {
                            const uint32_t ci_n = (it + 1u) * kNpuNum;
                            const uint32_t r_n = std::min<uint32_t>(kNpuNum, full_chunks - ci_n);
                            const uint64_t off_n = ch_off + static_cast<uint64_t>(ci_n) * w_chunk * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(r_n, w_chunk, w_chunk, DmaFormat::Bf16,
                                                           cfg.tag_input, cfg.offset_input + off_n, x_bf[(it + 1u) & 1u]));
                        }
                        emit_norm_tiu(r, w_chunk, x_bf[it & 1u], out_bf[it & 1u]);
                        st.parallel_end();
                    }
                    const uint32_t last_it = n_iters - 1u;
                    const uint32_t ci_l = last_it * kNpuNum;
                    const uint32_t r_l = std::min<uint32_t>(kNpuNum, full_chunks - ci_l);
                    const uint64_t off_l = ch_off + static_cast<uint64_t>(ci_l) * w_chunk * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(r_l, w_chunk, w_chunk, DmaFormat::Bf16,
                                                   out_bf[last_it & 1u], cfg.tag_output, cfg.offset_output + off_l));
                }
                if (rem_w > 0) {
                    const uint64_t off = ch_off + static_cast<uint64_t>(full_chunks) * w_chunk * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(1, rem_w, rem_w, DmaFormat::Bf16,
                                                   cfg.tag_input, cfg.offset_input + off, x_bf[0]));
                    emit_norm_tiu(1, rem_w, x_bf[0], out_bf[0]);
                    st.emit_dma_tensor(make_l2s_2d(1, rem_w, rem_w, DmaFormat::Bf16,
                                                   out_bf[0], cfg.tag_output, cfg.offset_output + off));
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
// 6. emit_layout_transform_2d_4core (NCHW <-> NHWC via 4-core GDMA + LMEM WcTs)
// ============================================================================

uint32_t emit_layout_transform_2d_4core(MultiCoreCmdBuffer& cmd_buf, const LayoutTransform2dConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.H == 0 || cfg.W == 0) {
        throw std::invalid_argument("LayoutTransform2dConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t HW = cfg.H * cfg.W;
    const uint32_t C = cfg.C;
    const uint32_t C_pad = (cfg.C_padded > 0u) ? std::max(cfg.C_padded, C) : C;

    uint32_t hw_start[kCoreNum] = {0}, hw_len[kCoreNum] = {0};
    partition_balanced(HW, num_cores, hw_start, hw_len);

    // Tiled 2D transpose in LMEM using WcTs (dst [tw_hw, tw_c] <-> [tw_c, tw_hw]).
    // Widen spatial tile up to 256 when LMEM permits (4x fewer GDMA/TIU cmds & 512B bursts).
    // When !nchw_to_nhwc and post_act != None, apply FP32 activation in-LMEM before L2S store!
    const bool has_act = (!cfg.nchw_to_nhwc && cfg.post_act != DiffusionActKind::None);
    const bool has_res = (!cfg.nchw_to_nhwc && cfg.fuse_residual);
    const bool has_spad = (cfg.nchw_to_nhwc && cfg.spatial_pad > 0u);
    const uint32_t spad = has_spad ? cfg.spatial_pad : 0u;
    const uint32_t max_hw = has_spad ? cfg.W : std::max<uint32_t>(1u, *std::max_element(hw_len, hw_len + num_cores));
    // Widen tc_cap up to 256 so C=128/256 NHWC transfers are 100% contiguous (stride_mul=1, zero strided penalty)
    const uint32_t tc_cap = std::min<uint32_t>(C, 256u);
    auto calc_lmem = [&](uint32_t tc, uint32_t thw) -> uint32_t {
        uint32_t used = align64(lmem_tensor_bytes(tc, thw, TiuPrec::Bf16)) +
                        align64(lmem_tensor_bytes(thw, tc, TiuPrec::Bf16));
        if (has_res) {
            used += align64(lmem_tensor_bytes(tc, thw, TiuPrec::Bf16));
        }
        if (has_act || has_res) {
            const uint32_t f32_sz = align64(lmem_tensor_bytes(tc, thw, TiuPrec::Fp32));
            uint32_t n_f32 = has_res ? 2u : 1u;
            if (has_act) {
                if (cfg.post_act == DiffusionActKind::Silu || cfg.post_act == DiffusionActKind::GeluErf) {
                    n_f32 = std::max(n_f32, 6u);
                } else if (cfg.post_act == DiffusionActKind::GeluTanh) {
                    n_f32 = std::max(n_f32, 5u);
                }
            }
            used += n_f32 * f32_sz;
        }
        return used;
    };
    uint32_t thw_cap = std::min<uint32_t>(max_hw, 512u);
    while (thw_cap > 64u && calc_lmem(tc_cap, thw_cap) > kLaneSize) {
        thw_cap /= 2u;
    }
    while (thw_cap > 16u && calc_lmem(tc_cap, thw_cap) > kLaneSize) {
        thw_cap = std::max<uint32_t>(16u, thw_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_l = alloc(cfg.nchw_to_nhwc ? lmem_tensor_bytes(tc_cap, thw_cap, TiuPrec::Bf16)
                                                : lmem_tensor_bytes(thw_cap, tc_cap, TiuPrec::Bf16));
    const uint32_t b_l = alloc(cfg.nchw_to_nhwc ? lmem_tensor_bytes(thw_cap, tc_cap, TiuPrec::Bf16)
                                                : lmem_tensor_bytes(tc_cap, thw_cap, TiuPrec::Bf16));
    const uint32_t res_bf = has_res ? alloc(lmem_tensor_bytes(tc_cap, thw_cap, TiuPrec::Bf16)) : 0u;
    uint32_t x_f = 0, res_f = 0, t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    if (has_act || has_res) {
        const uint32_t f32_sz = lmem_tensor_bytes(tc_cap, thw_cap, TiuPrec::Fp32);
        x_f = alloc(f32_sz);
        if (has_act && (cfg.post_act == DiffusionActKind::Silu || cfg.post_act == DiffusionActKind::GeluErf)) {
            t0 = alloc(f32_sz); t1 = alloc(f32_sz); t2 = alloc(f32_sz); t3 = alloc(f32_sz); t4 = alloc(f32_sz);
            res_f = t0;
        } else if (has_act && cfg.post_act == DiffusionActKind::GeluTanh) {
            t0 = alloc(f32_sz); t1 = alloc(f32_sz); t2 = alloc(f32_sz); t3 = alloc(f32_sz);
            res_f = t0;
        } else if (has_res) {
            res_f = alloc(f32_sz);
        }
    }

    if (has_spad) {
        // Row-sharded NCHW -> zero-bordered NHWC [N, H+2*spad, W+2*spad, C_pad]
        const uint32_t H_pad = cfg.H + 2u * spad;
        const uint32_t W_pad = cfg.W + 2u * spad;
        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_balanced(cfg.H, num_cores, h_start, h_len);
        for (uint32_t core = 0; core < num_cores; ++core) {
            if (h_len[core] == 0 && core > 0u) continue;
            auto& st = cmd_buf.core(core);
            for (uint32_t n = 0; n < cfg.N; ++n) {
                const uint64_t nchw_base = static_cast<uint64_t>(n) * C * HW * 2ULL;
                const uint64_t nhwc_base = static_cast<uint64_t>(n) * H_pad * W_pad * C_pad * 2ULL;
                // Core 0 zeros top & bottom padded rows
                if (core == 0u) {
                    const uint32_t row_elems = W_pad * C_pad;
                    const uint32_t max_w = 32768u;
                    for (uint32_t pr = 0; pr < spad; ++pr) {
                        for (uint32_t y_zero : {pr, cfg.H + spad + pr}) {
                            const uint64_t roff = nhwc_base + static_cast<uint64_t>(y_zero) * row_elems * 2ULL;
                            for (uint32_t e0 = 0; e0 < row_elems; e0 += max_w) {
                                const uint32_t te = std::min(max_w, row_elems - e0);
                                st.emit_dma_tensor(make_ddr_fill_const_2d(1, te, te, DmaFormat::Bf16, 0u,
                                                                          cfg.tag_out, cfg.offset_out + roff + static_cast<uint64_t>(e0) * 2ULL));
                            }
                        }
                    }
                }
                if (h_len[core] == 0) continue;
                // Each core zeros left & right border pixels for its owned rows
                {
                    const uint32_t border_w = spad * C_pad;
                    const uint32_t row_stride = W_pad * C_pad;
                    const uint64_t l_off = nhwc_base + static_cast<uint64_t>(h_start[core] + spad) * row_stride * 2ULL;
                    const uint64_t r_off = l_off + static_cast<uint64_t>(cfg.W + spad) * C_pad * 2ULL;
                    st.emit_dma_tensor(make_ddr_fill_const_2d(h_len[core], border_w, row_stride, DmaFormat::Bf16, 0u,
                                                              cfg.tag_out, cfg.offset_out + l_off));
                    st.emit_dma_tensor(make_ddr_fill_const_2d(h_len[core], border_w, row_stride, DmaFormat::Bf16, 0u,
                                                              cfg.tag_out, cfg.offset_out + r_off));
                }
                for (uint32_t ly = 0; ly < h_len[core]; ++ly) {
                    const uint32_t y = h_start[core] + ly;
                    const uint64_t dst_row = nhwc_base + (static_cast<uint64_t>(y + spad) * W_pad + spad) * C_pad * 2ULL;
                    if (C_pad > C) {
                        st.emit_dma_tensor(make_ddr_fill_const_2d(cfg.W, C_pad - C, C_pad, DmaFormat::Bf16, 0u,
                                                                  cfg.tag_out, cfg.offset_out + dst_row + static_cast<uint64_t>(C) * 2ULL));
                    }
                    for (uint32_t x0 = 0; x0 < cfg.W; x0 += thw_cap) {
                        const uint32_t tx = std::min(thw_cap, cfg.W - x0);
                        const uint32_t p0 = y * cfg.W + x0;
                        for (uint32_t c0 = 0; c0 < C; c0 += tc_cap) {
                            const uint32_t tc = std::min(tc_cap, C - c0);
                            const uint64_t nchw_off = nchw_base + (static_cast<uint64_t>(c0) * HW + p0) * 2ULL;
                            const uint64_t nhwc_off = dst_row + (static_cast<uint64_t>(x0) * C_pad + c0) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tc, tx, HW, DmaFormat::Bf16, cfg.tag_in, cfg.offset_in + nchw_off, a_l));
                            emit_wc_ts_2d(st, TiuPrec::Bf16, tx, tc, b_l, a_l);
                            st.emit_dma_tensor(make_l2s_2d(tx, tc, C_pad, DmaFormat::Bf16, b_l, cfg.tag_out, cfg.offset_out + nhwc_off));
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

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (hw_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);

        for (uint32_t n = 0; n < cfg.N; ++n) {
            const uint64_t nchw_base = static_cast<uint64_t>(n) * C * HW * 2ULL;
            const uint64_t nhwc_base = static_cast<uint64_t>(n) * HW * C_pad * 2ULL;

            // Zero padded trailing channel columns in NHWC output if C_pad > C
            if (cfg.nchw_to_nhwc && C_pad > C) {
                const uint32_t pad_cols = C_pad - C;
                const uint32_t max_h = 32768u;
                for (uint32_t p = 0; p < hw_len[core]; p += max_h) {
                    const uint32_t tp = std::min(max_h, hw_len[core] - p);
                    const uint64_t dst_off = nhwc_base + (static_cast<uint64_t>(hw_start[core] + p) * C_pad + C) * 2ULL;
                    st.emit_dma_tensor(make_ddr_fill_const_2d(tp, pad_cols, C_pad, DmaFormat::Bf16, 0u,
                                                              cfg.tag_out, cfg.offset_out + dst_off));
                }
            }

            for (uint32_t lp = 0; lp < hw_len[core]; lp += thw_cap) {
                const uint32_t tp = std::min(thw_cap, hw_len[core] - lp);
                const uint32_t p0 = hw_start[core] + lp;
                for (uint32_t c0 = 0; c0 < C; c0 += tc_cap) {
                    const uint32_t tc = std::min(tc_cap, C - c0);
                    const uint64_t nchw_off = nchw_base + (static_cast<uint64_t>(c0) * HW + p0) * 2ULL;
                    const uint64_t nhwc_off = nhwc_base + (static_cast<uint64_t>(p0) * C_pad + c0) * 2ULL;

                    if (cfg.nchw_to_nhwc) {
                        st.emit_dma_tensor(make_s2l_2d(tc, tp, HW, DmaFormat::Bf16, cfg.tag_in, cfg.offset_in + nchw_off, a_l));
                        emit_wc_ts_2d(st, TiuPrec::Bf16, tp, tc, b_l, a_l);
                        st.emit_dma_tensor(make_l2s_2d(tp, tc, C_pad, DmaFormat::Bf16, b_l, cfg.tag_out, cfg.offset_out + nhwc_off));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(tp, tc, C_pad, DmaFormat::Bf16, cfg.tag_in, cfg.offset_in + nhwc_off, a_l));
                        if (has_res) {
                            st.emit_dma_tensor(make_s2l_2d(tc, tp, HW, DmaFormat::Bf16, cfg.tag_residual, cfg.offset_residual + nchw_off, res_bf));
                        }
                        emit_wc_ts_2d(st, TiuPrec::Bf16, tc, tp, b_l, a_l);
                        if (has_act || has_res) {
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, tp, x_f, b_l);
                            if (has_act) {
                                if (cfg.post_act == DiffusionActKind::Silu) {
                                    emit_lmem_fp32_silu(st, tc, tp, x_f, x_f, t4, t0, t1, t2, t3);
                                } else if (cfg.post_act == DiffusionActKind::GeluTanh) {
                                    emit_lmem_fp32_gelu_tanh(st, tc, tp, x_f, x_f, t0, t1, t2, t3);
                                } else if (cfg.post_act == DiffusionActKind::GeluErf) {
                                    emit_lmem_fp32_gelu_erf(st, tc, tp, x_f, x_f, t0, t1, t2, t3, t4);
                                } else if (cfg.post_act == DiffusionActKind::Relu) {
                                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tc, tp, x_f, x_f, f32_bits(0.0f));
                                }
                            }
                            if (has_res) {
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, tp, res_f, res_bf);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, tp, x_f, x_f, res_f);
                            }
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, tp, b_l, x_f);
                        }
                        st.emit_dma_tensor(make_l2s_2d(tc, tp, HW, DmaFormat::Bf16, b_l, cfg.tag_out, cfg.offset_out + nchw_off));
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

// ============================================================================
// 7. emit_im2col_2d_4core (Hardware-DMA 4-Core Tiled 2D IM2COL on NHWC BF16)
// ============================================================================

uint32_t emit_im2col_2d_4core(MultiCoreCmdBuffer& cmd_buf, const Im2Col2dConfig& cfg) {
    const uint32_t OH = calc_conv2d_out_dim(cfg.IH, cfg.KH, cfg.stride_h, cfg.pad_top, cfg.pad_bottom, cfg.dil_h);
    const uint32_t OW = calc_conv2d_out_dim(cfg.IW, cfg.KW, cfg.stride_w, cfg.pad_left, cfg.pad_right, cfg.dil_w);
    if (OH == 0 || OW == 0 || cfg.IC == 0 || cfg.KH == 0 || cfg.KW == 0) {
        throw std::invalid_argument("Im2Col2dConfig: invalid conv2d geometry");
    }
    const uint32_t oh_start = cfg.oh_start;
    const uint32_t oh_count = (cfg.oh_count > 0u) ? std::min(cfg.oh_count, OH - oh_start) : (OH - oh_start);
    if (oh_count == 0) return 0;

    const uint32_t ic_stride = (cfg.IC_stride > 0u) ? cfg.IC_stride : cfg.IC;
    const uint32_t k_raw = cfg.KH * cfg.KW * cfg.IC;
    const uint32_t k_pad = (cfg.k_pad > 0u) ? std::max(cfg.k_pad, k_raw) : align_up(k_raw, 16u);
    const uint32_t num_cores = cmd_buf.num_cores();

    uint32_t core_r0[kCoreNum] = {0}, core_rlen[kCoreNum] = {0};
    partition_balanced(oh_count, num_cores, core_r0, core_rlen);

    const bool has_any_pad = (cfg.pad_top > 0u || cfg.pad_bottom > 0u ||
                              cfg.pad_left > 0u || cfg.pad_right > 0u ||
                              k_pad > k_raw);

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (core_rlen[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t local_oh0 = core_r0[c];
        const uint32_t local_oh_cnt = core_rlen[c];
        const uint32_t global_oh0 = oh_start + local_oh0;
        const uint32_t global_oh1 = global_oh0 + local_oh_cnt;

        // Zero-fill output slice when border padding or K padding exists (100% NaN-proof!)
        if (has_any_pad) {
            const uint32_t total_rows = local_oh_cnt * OW;
            const uint32_t max_h = 32768u;
            for (uint32_t r = 0; r < total_rows; r += max_h) {
                const uint32_t tr = std::min(max_h, total_rows - r);
                const uint64_t dst_off = (static_cast<uint64_t>(local_oh0) * OW + r) * k_pad * 2ULL;
                st.emit_dma_tensor(make_ddr_fill_const_2d(tr, k_pad, k_pad, DmaFormat::Bf16, 0u,
                                                          cfg.tag_out, cfg.offset_out + dst_off));
            }
        }

        // For each kernel tap (ky, kx), emit ONE 3D strided DDR->DDR GDMA descriptor!
        for (uint32_t ky = 0; ky < cfg.KH; ++ky) {
            // Valid global oh in [global_oh0, global_oh1) such that 0 <= oh*stride_h - pad_top + ky*dil_h < IH
            uint32_t v_oh_lo = global_oh0;
            uint32_t v_oh_hi = global_oh1;
            const int32_t y_bias = static_cast<int32_t>(ky * cfg.dil_h) - static_cast<int32_t>(cfg.pad_top);
            while (v_oh_lo < v_oh_hi && static_cast<int32_t>(v_oh_lo * cfg.stride_h) + y_bias < 0) {
                ++v_oh_lo;
            }
            while (v_oh_hi > v_oh_lo &&
                   static_cast<int32_t>((v_oh_hi - 1u) * cfg.stride_h) + y_bias >= static_cast<int32_t>(cfg.IH)) {
                --v_oh_hi;
            }
            if (v_oh_lo >= v_oh_hi) continue;
            const uint32_t valid_oh = v_oh_hi - v_oh_lo;
            const uint32_t ih0 = static_cast<uint32_t>(static_cast<int32_t>(v_oh_lo * cfg.stride_h) + y_bias);

            for (uint32_t kx = 0; kx < cfg.KW; ++kx) {
                uint32_t v_ow_lo = 0;
                uint32_t v_ow_hi = OW;
                const int32_t x_bias = static_cast<int32_t>(kx * cfg.dil_w) - static_cast<int32_t>(cfg.pad_left);
                while (v_ow_lo < v_ow_hi && static_cast<int32_t>(v_ow_lo * cfg.stride_w) + x_bias < 0) {
                    ++v_ow_lo;
                }
                while (v_ow_hi > v_ow_lo &&
                       static_cast<int32_t>((v_ow_hi - 1u) * cfg.stride_w) + x_bias >= static_cast<int32_t>(cfg.IW)) {
                    --v_ow_hi;
                }
                if (v_ow_lo >= v_ow_hi) continue;
                const uint32_t valid_ow = v_ow_hi - v_ow_lo;
                const uint32_t iw0 = static_cast<uint32_t>(static_cast<int32_t>(v_ow_lo * cfg.stride_w) + x_bias);
                const uint32_t tap_col = (ky * cfg.KW + kx) * cfg.IC;

                const uint64_t src_off = (static_cast<uint64_t>(ih0) * cfg.IW + iw0) * ic_stride * 2ULL;
                const uint64_t dst_off = ((static_cast<uint64_t>(v_oh_lo - oh_start) * OW + v_ow_lo) * k_pad + tap_col) * 2ULL;

                DmaTensorDesc d;
                d.stride_enable = 1;
                d.src_data_format = DmaFormat::Bf16;
                d.src_nsize = 1;
                d.src_csize = static_cast<uint16_t>(valid_oh);
                d.src_hsize = static_cast<uint16_t>(valid_ow);
                d.src_wsize = static_cast<uint16_t>(cfg.IC);
                d.src_nstride = valid_oh * cfg.stride_h * cfg.IW * ic_stride;
                d.src_cstride = cfg.stride_h * cfg.IW * ic_stride;
                d.src_hstride = cfg.stride_w * ic_stride;
                d.src_wstride = 1;

                d.dst_nsize = 1;
                d.dst_csize = static_cast<uint16_t>(valid_oh);
                d.dst_hsize = static_cast<uint16_t>(valid_ow);
                d.dst_wsize = static_cast<uint16_t>(cfg.IC);
                d.dst_nstride = valid_oh * OW * k_pad;
                d.dst_cstride = OW * k_pad;
                d.dst_hstride = k_pad;
                d.dst_wstride = 1;

                d.src_addr = make_tagged_addr(cfg.tag_in, cfg.offset_in + src_off);
                d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + dst_off);
                st.emit_dma_tensor(d);
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u; // Pure GDMA, 0 LMEM used!
}

// ============================================================================
// 8. emit_conv2d_4core (Generic 1/2/4-Core 2D Convolution)
// ============================================================================

// Direct zero-IM2COL 3x3 stride=1 pad=1 BF16 Conv2D on zero-bordered NHWC [N, H+2, W+2, IC] -> NHWC [N, H, W, OC_pad].
// Reads (th+2)x(tw+2) ONCE from DDR (3x less activation traffic!), uses L2L lane-shift DMA for kx=0,1,2,
// intra-lane LMEM row offsets for ky=0,1,2, and double-buffers x_pack/w_buf + next-tile x_raw for full TIU||GDMA overlap!
static uint32_t emit_conv2d_3x3_direct_4core(MultiCoreCmdBuffer& cmd_buf, const Conv2dConfig& cfg,
                                             uint8_t nhwc_in_tag, uint64_t nhwc_in_base,
                                             uint8_t nhwc_out_tag, uint64_t nhwc_out_base,
                                             uint16_t end_barrier_msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.IH;
    const uint32_t W = cfg.IW;
    const uint32_t IC = cfg.IC;
    const uint32_t OC_pad = align_up(cfg.OC, 16u);
    const uint32_t H_pad = H + 2u;
    const uint32_t W_pad = W + 2u;
    const uint32_t K_full = 9u * IC;

    uint32_t oh_start[kCoreNum] = {0}, oh_len[kCoreNum] = {0};
    partition_balanced(H, num_cores, oh_start, oh_len);
    const uint32_t max_core_oh = std::max<uint32_t>(1u, *std::max_element(oh_len, oh_len + num_cores));

    uint32_t tw = kNpuNum;
    for (uint32_t cand : {64u, 48u, 32u, 16u}) {
        if (cand <= W && (W % cand) == 0) { tw = cand; break; }
    }

    uint32_t chosen_th = 0, chosen_tk = 0, chosen_tn = 0;
    auto calc_lmem = [&](uint32_t th, uint32_t tk, uint32_t tn_c) -> uint32_t {
        const uint32_t tm = th * tw;
        const uint32_t num_nt = OC_pad / tn_c;
        const uint32_t x_w_eu_c = align_up(tk, kEuBytes / 2u);
        const uint32_t x_raw_rb = div_up(tw + 2u, kNpuNum) * x_w_eu_c * 2u;
        const uint32_t x_pack_rb = (tw / kNpuNum) * x_w_eu_c * 2u;
        uint32_t used = 0;
        auto add = [&](uint32_t sz) { used += align64(sz); };
        add((th + 2u) * x_raw_rb);                         // x_raw (single DDR read per tile!)
        add((th + 2u) * x_pack_rb);                        // x_pack[0]
        add((th + 2u) * x_pack_rb);                        // x_pack[1]
        add(2u * align64(lmem_tensor_bytes(tn_c, tk, TiuPrec::Bf16))); // w_buf[0..1]
        add(num_nt * align64(lmem_tensor_bytes(tm, tn_c, TiuPrec::Fp32))); // y_all[num_nt]
        add(lmem_tensor_bytes(tm, tn_c, TiuPrec::Bf16));                   // y_bf
        if (cfg.has_bias) {
            add(lmem_tensor_bytes(1u, tn_c, TiuPrec::Fp32));
            add(lmem_tensor_bytes(kNpuNum, tn_c, TiuPrec::Fp32));
        }
        return used;
    };

    // Prefer largest tm = th*tw (<= 1024), then largest tk (ideally tk == IC), then largest tn (ideally tn == OC_pad for stride_mul=1!).
    for (uint32_t th_c : {16u, 8u, 4u, 2u, 1u}) {
        const uint32_t th = std::min(th_c, max_core_oh);
        if (th * tw > 1024u) continue;
        for (uint32_t tk_c : {512u, 256u, 128u, 64u, 32u, 16u}) {
            if (tk_c > IC || (IC % tk_c) != 0) continue;
            for (uint32_t tn_c : {512u, 256u, 128u, 64u, 32u, 16u}) {
                if (tn_c > OC_pad || (OC_pad % tn_c) != 0) continue;
                if (calc_lmem(th, tk_c, tn_c) <= kLaneSize) {
                    chosen_th = th;
                    chosen_tk = tk_c;
                    chosen_tn = tn_c;
                    break;
                }
            }
            if (chosen_th > 0u) break;
        }
        if (chosen_th > 0u) break;
    }
    if (chosen_th == 0u) {
        throw std::runtime_error("emit_conv2d_3x3_direct_4core: failed to find LMEM tiling");
    }

    const uint32_t tm_cap = chosen_th * tw;
    const uint32_t num_nt = OC_pad / chosen_tn;
    const uint32_t num_kt = IC / chosen_tk;
    // Exact EU-aligned slice stride per spatial row (matches TIU AlignEu & DMA; do NOT align64!).
    const uint32_t x_w_eu = align_up(chosen_tk, kEuBytes / 2u);
    const uint32_t x_raw_row_elems = div_up(tw + 2u, kNpuNum) * x_w_eu;
    const uint32_t x_raw_row_bytes = x_raw_row_elems * 2u;
    const uint32_t x_row_elems = (tw / kNpuNum) * x_w_eu;
    const uint32_t x_row_bytes = x_row_elems * 2u;
    const uint32_t y_w_eu = align_up(chosen_tn, kEuBytes / 2u);
    const uint32_t y_out_row_elems = (tw / kNpuNum) * y_w_eu;
    const uint32_t y_slot_stride = align64(lmem_tensor_bytes(tm_cap, chosen_tn, TiuPrec::Fp32));
    const uint32_t w_one_bytes = align64(lmem_tensor_bytes(chosen_tn, chosen_tk, TiuPrec::Bf16));

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_raw = alloc((chosen_th + 2u) * x_raw_row_bytes);
    const uint32_t x_pack[2] = {alloc((chosen_th + 2u) * x_row_bytes),
                                alloc((chosen_th + 2u) * x_row_bytes)};
    const uint32_t w_buf[2] = {alloc(w_one_bytes), alloc(w_one_bytes)};
    const uint32_t y_all_base = alloc(num_nt * y_slot_stride);
    const uint32_t y_bf = alloc(lmem_tensor_bytes(tm_cap, chosen_tn, TiuPrec::Bf16));
    const uint32_t bias0 = cfg.has_bias ? alloc(lmem_tensor_bytes(1u, chosen_tn, TiuPrec::Fp32)) : 0u;
    const uint32_t bias_bc = cfg.has_bias ? alloc(lmem_tensor_bytes(kNpuNum, chosen_tn, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (oh_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t oh_end = oh_start[c] + oh_len[c];

        for (uint32_t n = 0; n < cfg.N; ++n) {
            const uint64_t n_in_off = nhwc_in_base + static_cast<uint64_t>(n) * H_pad * W_pad * IC * 2ULL;
            const uint64_t n_out_off = nhwc_out_base + static_cast<uint64_t>(n) * H * W * OC_pad * 2ULL;

            auto emit_load_x_raw = [&](uint32_t oh_p, uint32_t th_p, uint32_t ow_p, uint32_t k0_p) {
                const uint64_t src_off = n_in_off +
                    ((static_cast<uint64_t>(oh_p) * W_pad + ow_p) * IC + k0_p) * 2ULL;
                DmaTensorDesc dx;
                dx.stride_enable = 1;
                dx.src_data_format = DmaFormat::Bf16;
                dx.src_nsize = static_cast<uint16_t>(th_p + 2u);
                dx.src_csize = static_cast<uint16_t>(tw + 2u);
                dx.src_hsize = 1;
                dx.src_wsize = static_cast<uint16_t>(chosen_tk);
                dx.src_nstride = W_pad * IC;
                dx.src_cstride = IC;
                dx.src_hstride = IC;
                dx.src_wstride = 1;
                dx.dst_nsize = static_cast<uint16_t>(th_p + 2u);
                dx.dst_csize = static_cast<uint16_t>(tw + 2u);
                dx.dst_hsize = 1;
                dx.dst_wsize = static_cast<uint16_t>(chosen_tk);
                dx.dst_nstride = x_raw_row_elems;
                dx.dst_cstride = x_w_eu;
                dx.dst_hstride = x_w_eu;
                dx.dst_wstride = 1;
                dx.src_addr = make_tagged_addr(nhwc_in_tag, src_off);
                dx.dst_addr = make_lmem_dma_addr(x_raw);
                st.emit_dma_tensor(dx);
            };

            auto emit_l2l_pack_x = [&](uint32_t th_p, uint32_t kx, uint32_t dst_x) {
                DmaTensorDesc dp;
                dp.stride_enable = 1;
                dp.src_data_format = DmaFormat::Bf16;
                dp.src_nsize = static_cast<uint16_t>(th_p + 2u);
                dp.src_csize = static_cast<uint16_t>(tw);
                dp.src_hsize = 1;
                dp.src_wsize = static_cast<uint16_t>(chosen_tk);
                dp.src_nstride = x_raw_row_elems;
                dp.src_cstride = x_w_eu;
                dp.src_hstride = x_w_eu;
                dp.src_wstride = 1;
                dp.dst_nsize = static_cast<uint16_t>(th_p + 2u);
                dp.dst_csize = static_cast<uint16_t>(tw);
                dp.dst_hsize = 1;
                dp.dst_wsize = static_cast<uint16_t>(chosen_tk);
                dp.dst_nstride = x_row_elems;
                dp.dst_cstride = x_w_eu;
                dp.dst_hstride = x_w_eu;
                dp.dst_wstride = 1;
                dp.src_addr = make_lmem_dma_addr(kx * kLaneSize + x_raw);
                dp.dst_addr = make_lmem_dma_addr(dst_x);
                st.emit_dma_tensor(dp);
            };

            auto emit_load_w = [&](uint32_t kx_p, uint32_t ky_p, uint32_t k0_p, uint32_t t_idx, uint32_t dst_w) {
                const uint32_t tap_k_off = (ky_p * 3u + kx_p) * IC + k0_p;
                const uint32_t n0 = t_idx * chosen_tn;
                const uint64_t w_off = cfg.offset_weight +
                    (static_cast<uint64_t>(n0) * K_full + tap_k_off) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(chosen_tn, chosen_tk, K_full, DmaFormat::Bf16,
                                               cfg.tag_weight, w_off, dst_w));
            };

            // Preload first tile's x_raw once per batch
            bool x_raw_preloaded = false;
            for (uint32_t oh0 = oh_start[c]; oh0 < oh_end; oh0 += chosen_th) {
                const uint32_t cur_th = std::min(chosen_th, oh_end - oh0);
                const uint32_t cur_tm = cur_th * tw;

                for (uint32_t ow0 = 0; ow0 < W; ow0 += tw) {
                    const uint32_t total_steps = num_kt * 9u * num_nt;
                    auto decode_step = [&](uint32_t s, uint32_t& kt_i, uint32_t& kx_i, uint32_t& ky_i, uint32_t& t_i) {
                        t_i = s % num_nt;
                        const uint32_t r1 = s / num_nt;
                        ky_i = r1 % 3u;
                        const uint32_t r2 = r1 / 3u;
                        kx_i = r2 % 3u;
                        kt_i = r2 / 3u;
                    };

                    // Determine next (oh, ow) tile for cross-tile x_raw prefetch during kx==2
                    uint32_t nxt_oh = oh0, nxt_ow = ow0 + tw;
                    if (nxt_ow >= W) { nxt_ow = 0u; nxt_oh = oh0 + chosen_th; }
                    const bool has_next_tile = (nxt_oh < oh_end);
                    const uint32_t nxt_th = has_next_tile ? std::min(chosen_th, oh_end - nxt_oh) : 0u;

                    if (!x_raw_preloaded) {
                        emit_load_x_raw(oh0, cur_th, ow0, 0u);
                        x_raw_preloaded = true;
                    }
                    emit_l2l_pack_x(cur_th, 0u, x_pack[0]);
                    emit_load_w(0u, 0u, 0u, 0u, w_buf[0]);

                    bool first_acc = true;
                    for (uint32_t s = 0; s < total_steps; ++s) {
                        uint32_t kt_i, kx_i, ky_i, t_i;
                        decode_step(s, kt_i, kx_i, ky_i, t_i);
                        const uint32_t x_ky = x_pack[kx_i & 1u] + ky_i * x_row_bytes;
                        const uint32_t y_slot = y_all_base + t_i * y_slot_stride;

                        st.parallel_begin();
                        // Overlap next weight load with current Mm2
                        if (s + 1u < total_steps) {
                            uint32_t nkt, nkx, nky, nt_i;
                            decode_step(s + 1u, nkt, nkx, nky, nt_i);
                            emit_load_w(nkx, nky, nkt * chosen_tk, nt_i, w_buf[(s + 1u) & 1u]);
                        }
                        // Overlap next kx L2L pack (or next k0/tile x_raw DDR load when kx==2 and x_raw is dead!)
                        if (ky_i == 0u && t_i == 0u) {
                            if (kx_i + 1u < 3u) {
                                emit_l2l_pack_x(cur_th, kx_i + 1u, x_pack[(kx_i + 1u) & 1u]);
                            } else if (kt_i + 1u < num_kt) {
                                emit_load_x_raw(oh0, cur_th, ow0, (kt_i + 1u) * chosen_tk);
                            } else if (has_next_tile) {
                                emit_load_x_raw(nxt_oh, nxt_th, nxt_ow, 0u);
                            }
                        }
                        st.emit_mm2(make_mm2(Mm2EuType::NT, cur_tm, chosen_tn, chosen_tn, chosen_tk,
                                             x_ky, w_buf[s & 1u], y_slot,
                                             TiuPrec::Fp32, /*res_add=*/!first_acc));
                        st.parallel_end();
                        if (t_i + 1u == num_nt) first_acc = false;
                        if (kx_i == 2u && ky_i == 2u && t_i + 1u == num_nt && kt_i + 1u < num_kt) {
                            emit_l2l_pack_x(cur_th, 0u, x_pack[0]);
                        }
                    }

                    // Epilogue: optional bias add + BF16 cast + ONE 3D DMA store for all cur_th rows!
                    for (uint32_t t = 0; t < num_nt; ++t) {
                        const uint32_t n0 = t * chosen_tn;
                        const uint32_t y_slot = y_all_base + t * y_slot_stride;
                        if (cfg.has_bias) {
                            if (n0 + chosen_tn > cfg.OC) {
                                emit_ar_zero_f32(st, 1u, chosen_tn, bias0);
                                if (n0 < cfg.OC) {
                                    const uint32_t valid_b = cfg.OC - n0;
                                    st.emit_dma_tensor(make_s2l_2d(1u, valid_b, valid_b, DmaFormat::Fp32,
                                                                   cfg.tag_bias, cfg.offset_bias + static_cast<uint64_t>(n0) * 4ULL,
                                                                   bias0));
                                }
                            } else {
                                st.emit_dma_tensor(make_s2l_2d(1u, chosen_tn, chosen_tn, DmaFormat::Fp32,
                                                               cfg.tag_bias, cfg.offset_bias + static_cast<uint64_t>(n0) * 4ULL,
                                                               bias0));
                            }
                            emit_lane_bcast(st, TiuPrec::Fp32, chosen_tn, bias_bc, bias0);
                            emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_tm, chosen_tn, y_slot, y_slot, bias_bc);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_tm, chosen_tn, y_bf, y_slot);
                        {
                            const uint64_t dst_off = n_out_off +
                                ((static_cast<uint64_t>(oh0) * W + ow0) * OC_pad + n0) * 2ULL;
                            DmaTensorDesc dy;
                            dy.stride_enable = 1;
                            dy.src_data_format = DmaFormat::Bf16;
                            dy.src_nsize = static_cast<uint16_t>(cur_th);
                            dy.src_csize = static_cast<uint16_t>(tw);
                            dy.src_hsize = 1;
                            dy.src_wsize = static_cast<uint16_t>(chosen_tn);
                            dy.src_nstride = y_out_row_elems;
                            dy.src_cstride = y_w_eu;
                            dy.src_hstride = y_w_eu;
                            dy.src_wstride = 1;
                            dy.dst_nsize = static_cast<uint16_t>(cur_th);
                            dy.dst_csize = static_cast<uint16_t>(tw);
                            dy.dst_hsize = 1;
                            dy.dst_wsize = static_cast<uint16_t>(chosen_tn);
                            dy.dst_nstride = W * OC_pad;
                            dy.dst_cstride = OC_pad;
                            dy.dst_hstride = OC_pad;
                            dy.dst_wstride = 1;
                            dy.src_addr = make_lmem_dma_addr(y_bf);
                            dy.dst_addr = make_tagged_addr(nhwc_out_tag, dst_off);
                            st.emit_dma_tensor(dy);
                        }
                    }
                }
            }
        }
    }

    cmd_buf.emit_all_cores_barrier(end_barrier_msg);
    return peak_lmem;
}

uint32_t emit_conv2d_4core(MultiCoreCmdBuffer& cmd_buf, const Conv2dConfig& cfg) {
    const auto sp = plan_conv2d_scratch(cfg);
    if (cfg.N == 0 || sp.OH == 0 || sp.OW == 0 || cfg.IC == 0 || cfg.OC == 0) {
        throw std::invalid_argument("Conv2dConfig: invalid dimensions");
    }

    uint32_t peak_lmem = 0;
    const uint16_t end_slot = static_cast<uint16_t>(cfg.barrier_msg_id % 20u);
    uint32_t msg_seq = static_cast<uint32_t>(end_slot) + 1u;
    auto next_msg = [&]() -> uint16_t {
        uint16_t slot = static_cast<uint16_t>(msg_seq++ % 20u);
        if (slot == end_slot) {
            slot = static_cast<uint16_t>(msg_seq++ % 20u);
        }
        return static_cast<uint16_t>(0x18u + slot);
    };

    // Step 1: Optional NCHW -> NHWC transform
    uint8_t nhwc_in_tag = cfg.input_is_nchw ? cfg.tag_scratch : cfg.tag_in;
    uint64_t nhwc_in_base = cfg.input_is_nchw ? cfg.offset_nhwc_in : cfg.offset_in;
    const uint32_t ic_nhwc = sp.skip_im2col ? sp.k_pad : cfg.IC;
    if (cfg.input_is_nchw) {
        LayoutTransform2dConfig lt;
        lt.N = cfg.N;
        lt.C = cfg.IC;
        lt.C_padded = ic_nhwc;
        lt.H = cfg.IH;
        lt.W = cfg.IW;
        lt.nchw_to_nhwc = true;
        lt.spatial_pad = sp.use_direct_3x3 ? 1u : 0u;
        lt.tag_in = cfg.tag_in;
        lt.tag_out = nhwc_in_tag;
        lt.offset_in = cfg.offset_in;
        lt.offset_out = nhwc_in_base;
        lt.emit_end_barrier = true;
        lt.barrier_msg_id = next_msg();
        peak_lmem = std::max(peak_lmem, emit_layout_transform_2d_4core(cmd_buf, lt));
    }

    const bool write_nhwc_scratch = (cfg.output_is_nchw || sp.oc_pad != cfg.OC);
    const uint8_t nhwc_out_tag = write_nhwc_scratch ? cfg.tag_scratch : cfg.tag_out;
    const uint64_t nhwc_out_base = write_nhwc_scratch ? cfg.offset_nhwc_out : cfg.offset_out;

    // Step 2: Direct zero-IM2COL 3x3 Conv2D OR per-batch tiled IM2COL + 4-core GEMM
    if (sp.use_direct_3x3) {
        peak_lmem = std::max(peak_lmem,
                             emit_conv2d_3x3_direct_4core(cmd_buf, cfg,
                                                          nhwc_in_tag, nhwc_in_base,
                                                          nhwc_out_tag, nhwc_out_base,
                                                          next_msg()));
    } else {
    const uint32_t num_cores = cmd_buf.num_cores();
    // Spatial M-sharding: when activation pixels dominate OC (e.g. high-res VAE 128..512),
    // sharding along OH cuts im2col DDR reads by num_cores (1x vs 4x) and eliminates per-tile barriers!
    const bool spatial_shard_m = (!cfg.is_quantized && !sp.skip_im2col && num_cores > 1u &&
                                  sp.OH >= num_cores &&
                                  static_cast<uint64_t>(sp.OH) * sp.OW >= 4ULL * sp.oc_pad);

    for (uint32_t n = 0; n < cfg.N; ++n) {
        const uint64_t n_in_off = nhwc_in_base + static_cast<uint64_t>(n) * cfg.IH * cfg.IW * ic_nhwc * 2ULL;
        const uint64_t n_out_off = nhwc_out_base + static_cast<uint64_t>(n) * sp.OH * sp.OW * sp.oc_pad * 2ULL;

        auto emit_gemm_tile = [&](uint32_t M_tile, uint8_t act_tag, uint64_t act_off, uint64_t out_off,
                                  bool use_m_shard, const std::array<uint32_t, kCoreNum>& m_rows,
                                  bool emit_tile_barrier) {
            if (!cfg.is_quantized) {
                Bf16MatMulConfig mm;
                mm.M = M_tile;
                mm.K = sp.k_pad;
                mm.N = sp.oc_pad;
                mm.tag_input = act_tag;
                mm.offset_input = act_off;
                mm.tag_output = nhwc_out_tag;
                mm.offset_output = out_off;
                mm.tag_weight = cfg.tag_weight;
                mm.offset_weight = cfg.offset_weight;
                mm.has_bias = cfg.has_bias;
                mm.tag_bias = cfg.tag_bias;
                mm.offset_bias = cfg.offset_bias;
                mm.patch_slot_id = cfg.patch_slot_id;
                mm.bias_slot_id = cfg.bias_slot_id;
                mm.fuse_residual = (!write_nhwc_scratch && cfg.fuse_residual && cfg.post_act == DiffusionActKind::None);
                mm.tag_residual = cfg.tag_residual;
                mm.offset_residual = cfg.offset_residual + (out_off - nhwc_out_base);
                mm.post_act = MatMulPostAct::None;
                if (!cfg.fuse_residual) {
                    if (cfg.post_act == DiffusionActKind::GeluTanh) mm.post_act = MatMulPostAct::GeluTanh;
                    else if (cfg.post_act == DiffusionActKind::GeluErf) mm.post_act = MatMulPostAct::GeluErf;
                    else if (cfg.post_act == DiffusionActKind::Relu) mm.post_act = MatMulPostAct::Relu;
                }
                mm.emit_barriers = false;
                mm.shard_m = use_m_shard;
                mm.core_m_rows = m_rows;
                peak_lmem = std::max(peak_lmem, emit_bf16_matmul_4core(cmd_buf, mm));
                if (emit_tile_barrier) {
                    cmd_buf.emit_all_cores_barrier(next_msg());
                }
            } else {
                Dq2MatMulConfig mm;
                mm.M = M_tile;
                mm.K = sp.k_pad;
                mm.N = sp.oc_pad;
                mm.group_size = cfg.group_size;
                mm.weight_bits = cfg.weight_bits;
                mm.weight_signed = cfg.weight_signed;
                mm.sym_zp_bf16 = cfg.sym_zp_bf16;
                mm.tag_input = act_tag;
                mm.offset_input = act_off;
                mm.tag_output = nhwc_out_tag;
                mm.offset_output = out_off;
                mm.tag_weight = cfg.tag_weight;
                mm.offset_weight = cfg.offset_weight;
                mm.offset_weight_hi = cfg.offset_weight_hi;
                mm.tag_scale_zp = cfg.tag_scale_zp;
                mm.offset_scale_zp = cfg.offset_scale_zp;
                mm.patch_slot_id = cfg.patch_slot_id;
                mm.emit_barriers = false;
                auto tinfo = emit_dq2_matmul_4core(cmd_buf, mm);
                peak_lmem = std::max(peak_lmem, tinfo.peak_lmem_bytes_per_lane);
                cmd_buf.emit_all_cores_barrier(next_msg());

                if (cfg.has_bias) {
                    BiasAddConfig ba;
                    ba.M = M_tile;
                    ba.N = sp.oc_pad;
                    ba.tag_input = nhwc_out_tag;
                    ba.offset_input = out_off;
                    ba.tag_output = nhwc_out_tag;
                    ba.offset_output = out_off;
                    ba.tag_bias = cfg.tag_bias;
                    ba.offset_bias = cfg.offset_bias;
                    ba.bias_slot_id = cfg.bias_slot_id;
                    ba.emit_end_barrier = true;
                    ba.barrier_msg_id = next_msg();
                    peak_lmem = std::max(peak_lmem, emit_bias_add_4core(cmd_buf, ba));
                }
            }
        };

        if (sp.skip_im2col) {
            const uint32_t total_m = sp.OH * sp.OW;
            const bool shard_1x1_m = (!cfg.is_quantized && num_cores > 1u &&
                                      total_m >= num_cores &&
                                      static_cast<uint64_t>(total_m) >= 4ULL * sp.oc_pad);
            std::array<uint32_t, kCoreNum> m_rows = {0, 0, 0, 0};
            if (shard_1x1_m) {
                uint32_t r0[kCoreNum] = {0}, rlen[kCoreNum] = {0};
                partition_balanced(total_m, num_cores, r0, rlen);
                for (uint32_t c = 0; c < num_cores; ++c) m_rows[c] = rlen[c];
            }
            emit_gemm_tile(total_m, nhwc_in_tag, n_in_off, n_out_off, shard_1x1_m, m_rows, true);
        } else {
            uint32_t prev_cur_oh = 0;
            bool need_batch_end_barrier = false;
            for (uint32_t oh0 = 0; oh0 < sp.OH; oh0 += sp.tile_oh) {
                const uint32_t cur_oh = std::min(sp.tile_oh, sp.OH - oh0);
                const bool tile_m_shard = spatial_shard_m && (cur_oh >= num_cores);
                // If core slice boundaries shift (e.g. final partial tile), fence before reusing im2col scratch.
                if (need_batch_end_barrier && (!tile_m_shard || cur_oh != prev_cur_oh)) {
                    cmd_buf.emit_all_cores_barrier(next_msg());
                    need_batch_end_barrier = false;
                }
                Im2Col2dConfig im;
                im.IH = cfg.IH;
                im.IW = cfg.IW;
                im.IC = cfg.IC;
                im.IC_stride = ic_nhwc;
                im.KH = cfg.KH;
                im.KW = cfg.KW;
                im.stride_h = cfg.stride_h;
                im.stride_w = cfg.stride_w;
                im.pad_top = cfg.pad_top;
                im.pad_bottom = cfg.pad_bottom;
                im.pad_left = cfg.pad_left;
                im.pad_right = cfg.pad_right;
                im.dil_h = cfg.dil_h;
                im.dil_w = cfg.dil_w;
                im.oh_start = oh0;
                im.oh_count = cur_oh;
                im.k_pad = sp.k_pad;
                im.tag_in = nhwc_in_tag;
                im.offset_in = n_in_off;
                im.tag_out = cfg.tag_scratch;
                im.offset_out = cfg.offset_im2col;
                im.emit_end_barrier = !tile_m_shard;
                im.barrier_msg_id = next_msg();
                emit_im2col_2d_4core(cmd_buf, im);

                std::array<uint32_t, kCoreNum> m_rows = {0, 0, 0, 0};
                if (tile_m_shard) {
                    uint32_t r0[kCoreNum] = {0}, rlen[kCoreNum] = {0};
                    partition_balanced(cur_oh, num_cores, r0, rlen);
                    for (uint32_t c = 0; c < num_cores; ++c) m_rows[c] = rlen[c] * sp.OW;
                }
                const uint64_t tile_out_off = n_out_off + static_cast<uint64_t>(oh0) * sp.OW * sp.oc_pad * 2ULL;
                emit_gemm_tile(cur_oh * sp.OW, cfg.tag_scratch, cfg.offset_im2col, tile_out_off,
                               tile_m_shard, m_rows, !tile_m_shard);
                prev_cur_oh = cur_oh;
                need_batch_end_barrier = tile_m_shard;
            }
            if (need_batch_end_barrier) {
                cmd_buf.emit_all_cores_barrier(next_msg());
            }
        }
    }
    } // end else (!sp.use_direct_3x3)

    const bool already_fused_res = (!sp.use_direct_3x3 && !cfg.is_quantized && !write_nhwc_scratch &&
                                    cfg.fuse_residual && cfg.post_act == DiffusionActKind::None);
    const bool already_fused_act = (!sp.use_direct_3x3 && !cfg.is_quantized && !cfg.fuse_residual &&
                                    (cfg.post_act == DiffusionActKind::GeluTanh ||
                                     cfg.post_act == DiffusionActKind::GeluErf ||
                                     cfg.post_act == DiffusionActKind::Relu));
    const bool need_res = cfg.fuse_residual && !already_fused_res;
    const bool need_act = (cfg.post_act != DiffusionActKind::None) && !already_fused_act;
    const bool fuse_act_in_lt = (cfg.output_is_nchw && !need_res && need_act);
    const bool fuse_res_in_lt = (cfg.output_is_nchw && need_res && (!need_act || !cfg.act_after_residual));
    const bool fuse_both_in_lt = (fuse_res_in_lt && need_act && !cfg.act_after_residual);
    const bool has_step4 = ((need_res && !fuse_res_in_lt) || (need_act && !fuse_act_in_lt && !fuse_both_in_lt));

    // Step 3: Optional NHWC -> NCHW transform (with optional in-LMEM post_act & residual fusion!)
    bool step3_emitted_end = false;
    if (cfg.output_is_nchw) {
        LayoutTransform2dConfig lt;
        lt.N = cfg.N;
        lt.C = cfg.OC;
        lt.C_padded = sp.oc_pad;
        lt.H = sp.OH;
        lt.W = sp.OW;
        lt.nchw_to_nhwc = false;
        lt.post_act = (fuse_act_in_lt || fuse_both_in_lt) ? cfg.post_act : DiffusionActKind::None;
        lt.fuse_residual = fuse_res_in_lt;
        lt.tag_residual = cfg.tag_residual;
        lt.offset_residual = cfg.offset_residual;
        lt.tag_in = nhwc_out_tag;
        lt.offset_in = nhwc_out_base;
        lt.tag_out = cfg.tag_out;
        lt.offset_out = cfg.offset_out;
        lt.emit_end_barrier = has_step4 ? true : cfg.emit_end_barrier;
        lt.barrier_msg_id = has_step4 ? next_msg() : cfg.barrier_msg_id;
        peak_lmem = std::max(peak_lmem, emit_layout_transform_2d_4core(cmd_buf, lt));
        step3_emitted_end = !has_step4;
    } else if (sp.oc_pad != cfg.OC) {
        // Crop [N*OH*OW, OC_pad] -> [N*OH*OW, OC] via 4-core GDMA
        const uint32_t total_pix = cfg.N * sp.OH * sp.OW;
        const uint32_t num_cores = cmd_buf.num_cores();
        uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
        partition_balanced(total_pix, num_cores, p_start, p_len);
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (p_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            const uint32_t max_h = 32768u;
            for (uint32_t r = 0; r < p_len[c]; r += max_h) {
                const uint32_t tr = std::min(max_h, p_len[c] - r);
                DmaTensorDesc d;
                d.stride_enable = 1;
                d.src_data_format = DmaFormat::Bf16;
                d.src_nsize = 1; d.src_csize = 1; d.src_hsize = static_cast<uint16_t>(tr); d.src_wsize = static_cast<uint16_t>(cfg.OC);
                d.src_nstride = tr * sp.oc_pad; d.src_cstride = tr * sp.oc_pad; d.src_hstride = sp.oc_pad; d.src_wstride = 1;
                d.dst_nsize = 1; d.dst_csize = 1; d.dst_hsize = static_cast<uint16_t>(tr); d.dst_wsize = static_cast<uint16_t>(cfg.OC);
                d.dst_nstride = tr * cfg.OC; d.dst_cstride = tr * cfg.OC; d.dst_hstride = cfg.OC; d.dst_wstride = 1;
                d.src_addr = make_tagged_addr(nhwc_out_tag, nhwc_out_base + static_cast<uint64_t>(p_start[c] + r) * sp.oc_pad * 2ULL);
                d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + static_cast<uint64_t>(p_start[c] + r) * cfg.OC * 2ULL);
                st.emit_dma_tensor(d);
            }
        }
        if (has_step4) {
            cmd_buf.emit_all_cores_barrier(next_msg());
        } else if (cfg.emit_end_barrier) {
            cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
        }
        step3_emitted_end = !has_step4;
    }

    // Step 4: Optional residual add / post-activation (if not already fused inside BF16 GEMM)
    if (has_step4) {
        const uint32_t rows = cfg.output_is_nchw ? (cfg.N * cfg.OC) : (cfg.N * sp.OH);
        const uint32_t cols = cfg.output_is_nchw ? (sp.OH * sp.OW) : (sp.OW * cfg.OC);
        peak_lmem = std::max(peak_lmem,
                             emit_elemwise_post_4core(cmd_buf, rows, cols,
                                                      cfg.tag_out, cfg.offset_out,
                                                      need_res, cfg.tag_residual, cfg.offset_residual,
                                                      need_act ? cfg.post_act : DiffusionActKind::None,
                                                      cfg.tag_out, cfg.offset_out,
                                                      cfg.emit_end_barrier, cfg.barrier_msg_id,
                                                      cfg.act_after_residual));
    } else if (!step3_emitted_end && cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 9. emit_upsample_2d_4core (4-Core Nearest & Bilinear Upsample, NCHW BF16)
// ============================================================================

uint32_t emit_upsample_2d_4core(MultiCoreCmdBuffer& cmd_buf, const Upsample2dConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.IH == 0 || cfg.IW == 0 || cfg.OH == 0 || cfg.OW == 0) {
        throw std::invalid_argument("Upsample2dConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t total_nc = cfg.N * cfg.C;
    uint32_t nc_start[kCoreNum] = {0}, nc_len[kCoreNum] = {0};
    partition_balanced(total_nc, num_cores, nc_start, nc_len);

    if (cfg.mode == UpsampleMode2d::Nearest) {
        const bool is_int_scale = ((cfg.OH % cfg.IH) == 0u && (cfg.OW % cfg.IW) == 0u);
        for (uint32_t core = 0; core < num_cores; ++core) {
            if (nc_len[core] == 0) continue;
            auto& st = cmd_buf.core(core);

            if (is_int_scale) {
                // Fast exact integer Nearest Upsample (e.g. 2x in UNet/VAE):
                // Only sy * sx GDMA descriptors for ALL channels on this core!
                const uint32_t sy = cfg.OH / cfg.IH;
                const uint32_t sx = cfg.OW / cfg.IW;
                const uint64_t src_ch_bytes = static_cast<uint64_t>(cfg.IH) * cfg.IW * 2ULL;
                const uint64_t dst_ch_bytes = static_cast<uint64_t>(cfg.OH) * cfg.OW * 2ULL;

                for (uint32_t dy = 0; dy < sy; ++dy) {
                    for (uint32_t dx = 0; dx < sx; ++dx) {
                        DmaTensorDesc d;
                        d.stride_enable = 1;
                        d.src_data_format = DmaFormat::Bf16;
                        d.src_nsize = 1;
                        d.src_csize = static_cast<uint16_t>(nc_len[core]);
                        d.src_hsize = static_cast<uint16_t>(cfg.IH);
                        d.src_wsize = static_cast<uint16_t>(cfg.IW);
                        d.src_nstride = nc_len[core] * cfg.IH * cfg.IW;
                        d.src_cstride = cfg.IH * cfg.IW;
                        d.src_hstride = cfg.IW;
                        d.src_wstride = 1;

                        d.dst_nsize = 1;
                        d.dst_csize = static_cast<uint16_t>(nc_len[core]);
                        d.dst_hsize = static_cast<uint16_t>(cfg.IH);
                        d.dst_wsize = static_cast<uint16_t>(cfg.IW);
                        d.dst_nstride = nc_len[core] * cfg.OH * cfg.OW;
                        d.dst_cstride = cfg.OH * cfg.OW;
                        d.dst_hstride = sy * cfg.OW;
                        d.dst_wstride = sx;

                        d.src_addr = make_tagged_addr(cfg.tag_in,
                                                      cfg.offset_in + static_cast<uint64_t>(nc_start[core]) * src_ch_bytes);
                        d.dst_addr = make_tagged_addr(cfg.tag_out,
                                                      cfg.offset_out + static_cast<uint64_t>(nc_start[core]) * dst_ch_bytes +
                                                      (static_cast<uint64_t>(dy) * cfg.OW + dx) * 2ULL);
                        st.emit_dma_tensor(d);
                    }
                }
            } else {
                // Arbitrary non-integer Nearest Upsample: row-by-row + col-by-col strided DMA
                for (uint32_t oh = 0; oh < cfg.OH; ++oh) {
                    const uint32_t ih = std::min(cfg.IH - 1u, (oh * cfg.IH) / cfg.OH);
                    for (uint32_t ow = 0; ow < cfg.OW; ++ow) {
                        const uint32_t iw = std::min(cfg.IW - 1u, (ow * cfg.IW) / cfg.OW);
                        DmaTensorDesc d;
                        d.stride_enable = 1;
                        d.src_data_format = DmaFormat::Bf16;
                        d.src_nsize = 1; d.src_csize = static_cast<uint16_t>(nc_len[core]); d.src_hsize = 1; d.src_wsize = 1;
                        d.src_nstride = nc_len[core] * cfg.IH * cfg.IW; d.src_cstride = cfg.IH * cfg.IW; d.src_hstride = cfg.IW; d.src_wstride = 1;
                        d.dst_nsize = 1; d.dst_csize = static_cast<uint16_t>(nc_len[core]); d.dst_hsize = 1; d.dst_wsize = 1;
                        d.dst_nstride = nc_len[core] * cfg.OH * cfg.OW; d.dst_cstride = cfg.OH * cfg.OW; d.dst_hstride = cfg.OW; d.dst_wstride = 1;
                        d.src_addr = make_tagged_addr(cfg.tag_in,
                                                      cfg.offset_in + ((static_cast<uint64_t>(nc_start[core]) * cfg.IH + ih) * cfg.IW + iw) * 2ULL);
                        d.dst_addr = make_tagged_addr(cfg.tag_out,
                                                      cfg.offset_out + ((static_cast<uint64_t>(nc_start[core]) * cfg.OH + oh) * cfg.OW + ow) * 2ULL);
                        st.emit_dma_tensor(d);
                    }
                }
            }
        }
        if (cfg.emit_end_barrier) {
            cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
        }
        return 0u;
    }

    // Bilinear mode: separable 2-stage MatMul on each channel plane [IH, IW] -> [OH, IW] -> [OH, OW]
    //   Stage 1: T[OH, IW] = B_h[OH, IH] @ X[IH, IW]   (Mm2 NN)
    //   Stage 2: Y[OH, OW] = T[OH, IW]   @ B_w[OW, IW]^T (Mm2 NT)
    const uint32_t bh_tile = std::min<uint32_t>(cfg.OH, 32u);
    const uint32_t bw_tile = std::min<uint32_t>(cfg.OW, 32u);
    const uint32_t ih_tile = std::min<uint32_t>(cfg.IH, 64u);
    const uint32_t iw_tile = std::min<uint32_t>(cfg.IW, 64u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bh_l = alloc(lmem_tensor_bytes(bh_tile, ih_tile, TiuPrec::Bf16));
    const uint32_t x_l  = alloc(lmem_tensor_bytes(ih_tile, iw_tile, TiuPrec::Bf16));
    const uint32_t t_f  = alloc(lmem_tensor_bytes(bh_tile, iw_tile, TiuPrec::Fp32));
    const uint32_t t_bf = alloc(lmem_tensor_bytes(bh_tile, iw_tile, TiuPrec::Bf16));
    const uint32_t bw_l = alloc(lmem_tensor_bytes(bw_tile, iw_tile, TiuPrec::Bf16));
    const uint32_t y_f  = alloc(lmem_tensor_bytes(bh_tile, bw_tile, TiuPrec::Fp32));
    const uint32_t y_bf = alloc(lmem_tensor_bytes(bh_tile, bw_tile, TiuPrec::Bf16));
    if (cur > kLaneSize) {
        throw std::runtime_error("Upsample2d Bilinear LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (nc_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);

        for (uint32_t i = 0; i < nc_len[core]; ++i) {
            const uint32_t nc = nc_start[core] + i;
            const uint64_t x_ch = cfg.offset_in + static_cast<uint64_t>(nc) * cfg.IH * cfg.IW * 2ULL;
            const uint64_t t_ch = cfg.offset_scratch + static_cast<uint64_t>(nc) * cfg.OH * cfg.IW * 2ULL;
            const uint64_t y_ch = cfg.offset_out + static_cast<uint64_t>(nc) * cfg.OH * cfg.OW * 2ULL;

            // Stage 1: T[OH, IW] = B_h[OH, IH] @ X[IH, IW]
            for (uint32_t oh0 = 0; oh0 < cfg.OH; oh0 += bh_tile) {
                const uint32_t toh = std::min(bh_tile, cfg.OH - oh0);
                for (uint32_t iw0 = 0; iw0 < cfg.IW; iw0 += iw_tile) {
                    const uint32_t tiw = std::min(iw_tile, cfg.IW - iw0);
                    for (uint32_t ih0 = 0; ih0 < cfg.IH; ih0 += ih_tile) {
                        const uint32_t tih = std::min(ih_tile, cfg.IH - ih0);
                        st.emit_dma_tensor(make_s2l_2d(toh, tih, cfg.IH, DmaFormat::Bf16,
                                                       cfg.tag_weights, cfg.offset_bh + (static_cast<uint64_t>(oh0) * cfg.IH + ih0) * 2ULL, bh_l));
                        st.emit_dma_tensor(make_s2l_2d(tih, tiw, cfg.IW, DmaFormat::Bf16,
                                                       cfg.tag_in, x_ch + (static_cast<uint64_t>(ih0) * cfg.IW + iw0) * 2ULL, x_l));
                        st.emit_mm2(make_mm2(Mm2EuType::NN, toh, tiw, tih, tiw,
                                             bh_l, x_l, t_f, TiuPrec::Fp32, /*res_add=*/ih0 > 0));
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, toh, tiw, t_bf, t_f);
                    st.emit_dma_tensor(make_l2s_2d(toh, tiw, cfg.IW, DmaFormat::Bf16,
                                                   t_bf, cfg.tag_scratch, t_ch + (static_cast<uint64_t>(oh0) * cfg.IW + iw0) * 2ULL));
                }
            }

            // Stage 2: Y[OH, OW] = T[OH, IW] @ B_w[OW, IW]^T
            for (uint32_t oh0 = 0; oh0 < cfg.OH; oh0 += bh_tile) {
                const uint32_t toh = std::min(bh_tile, cfg.OH - oh0);
                for (uint32_t ow0 = 0; ow0 < cfg.OW; ow0 += bw_tile) {
                    const uint32_t tow = std::min(bw_tile, cfg.OW - ow0);
                    for (uint32_t iw0 = 0; iw0 < cfg.IW; iw0 += iw_tile) {
                        const uint32_t tiw = std::min(iw_tile, cfg.IW - iw0);
                        st.emit_dma_tensor(make_s2l_2d(toh, tiw, cfg.IW, DmaFormat::Bf16,
                                                       cfg.tag_scratch, t_ch + (static_cast<uint64_t>(oh0) * cfg.IW + iw0) * 2ULL, t_bf));
                        st.emit_dma_tensor(make_s2l_2d(tow, tiw, cfg.IW, DmaFormat::Bf16,
                                                       cfg.tag_weights, cfg.offset_bw + (static_cast<uint64_t>(ow0) * cfg.IW + iw0) * 2ULL, bw_l));
                        st.emit_mm2(make_mm2(Mm2EuType::NT, toh, tow, tow, tiw,
                                             t_bf, bw_l, y_f, TiuPrec::Fp32, /*res_add=*/iw0 > 0));
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, toh, tow, y_bf, y_f);
                    st.emit_dma_tensor(make_l2s_2d(toh, tow, cfg.OW, DmaFormat::Bf16,
                                                   y_bf, cfg.tag_out, y_ch + (static_cast<uint64_t>(oh0) * cfg.OW + ow0) * 2ULL));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// 10. emit_resnet_block_2d_4core (Fused 4-Core VAE / UNet 2D ResNet Block)
// ============================================================================

uint32_t emit_resnet_block_2d_4core(MultiCoreCmdBuffer& cmd_buf, const ResNetBlock2dConfig& cfg) {
    uint32_t peak = 0;
    const uint16_t base_slot = static_cast<uint16_t>(cfg.barrier_msg_id % 20u);
    auto stage_msg = [&](uint32_t step) -> uint16_t {
        return static_cast<uint16_t>(0x18u + ((base_slot + step) % 20u));
    };

    const uint8_t in_tag = cfg.tag_in ? cfg.tag_in : cfg.tag_act;
    const uint8_t out_tag = cfg.tag_out ? cfg.tag_out : cfg.tag_act;

    // 1. GroupNorm1 + SiLU: in -> h1
    GroupNorm2dConfig n1 = cfg.norm1;
    n1.N = cfg.N; n1.C = cfg.IC; n1.H = cfg.H; n1.W = cfg.W;
    n1.num_groups = cfg.num_groups; n1.eps = cfg.eps;
    n1.post_act = DiffusionActKind::Silu;
    n1.tag_input = in_tag; n1.offset_input = cfg.offset_in;
    n1.tag_output = cfg.tag_act; n1.offset_output = cfg.offset_h1;
    n1.emit_end_barrier = true; n1.barrier_msg_id = stage_msg(1u);
    peak = std::max(peak, emit_groupnorm_2d_4core(cmd_buf, n1));

    // 2. Conv1 (3x3): h1 -> h2
    Conv2dConfig c1 = cfg.conv1;
    c1.N = cfg.N; c1.IH = cfg.H; c1.IW = cfg.W; c1.IC = cfg.IC; c1.OC = cfg.OC;
    c1.input_is_nchw = true; c1.output_is_nchw = true;
    c1.tag_in = cfg.tag_act; c1.offset_in = cfg.offset_h1;
    c1.tag_out = cfg.tag_act; c1.offset_out = cfg.offset_h2;
    c1.fuse_residual = false; c1.post_act = DiffusionActKind::None;
    c1.emit_end_barrier = true; c1.barrier_msg_id = stage_msg(4u);
    peak = std::max(peak, emit_conv2d_4core(cmd_buf, c1));

    // 3. Optional timestep embedding broadcast add: h2 += temb[N, OC, 1, 1]
    if (cfg.has_temb) {
        peak = std::max(peak,
                        emit_nchw_channel_bias_add_4core(cmd_buf, cfg.N, cfg.OC, cfg.H, cfg.W,
                                                         cfg.tag_act, cfg.offset_h2,
                                                         cfg.tag_temb, cfg.offset_temb,
                                                         true, stage_msg(8u)));
    }

    // 4. GroupNorm2 + SiLU: h2 -> h3
    GroupNorm2dConfig n2 = cfg.norm2;
    n2.N = cfg.N; n2.C = cfg.OC; n2.H = cfg.H; n2.W = cfg.W;
    n2.num_groups = cfg.num_groups; n2.eps = cfg.eps;
    n2.post_act = DiffusionActKind::Silu;
    n2.tag_input = cfg.tag_act; n2.offset_input = cfg.offset_h2;
    n2.tag_output = cfg.tag_act; n2.offset_output = cfg.offset_h3;
    n2.emit_end_barrier = true; n2.barrier_msg_id = stage_msg(10u);
    peak = std::max(peak, emit_groupnorm_2d_4core(cmd_buf, n2));

    // 5. Optional 1x1 shortcut conv: in -> skip
    uint8_t skip_tag = in_tag;
    uint64_t skip_off = cfg.offset_in;
    if (cfg.has_shortcut) {
        Conv2dConfig sc = cfg.shortcut;
        sc.N = cfg.N; sc.IH = cfg.H; sc.IW = cfg.W; sc.IC = cfg.IC; sc.OC = cfg.OC;
        sc.KH = 1; sc.KW = 1; sc.stride_h = 1; sc.stride_w = 1;
        sc.pad_top = sc.pad_bottom = sc.pad_left = sc.pad_right = 0;
        sc.input_is_nchw = true; sc.output_is_nchw = true;
        sc.tag_in = in_tag; sc.offset_in = cfg.offset_in;
        sc.tag_out = cfg.tag_act; sc.offset_out = cfg.offset_skip;
        sc.fuse_residual = false; sc.post_act = DiffusionActKind::None;
        sc.emit_end_barrier = true; sc.barrier_msg_id = stage_msg(13u);
        peak = std::max(peak, emit_conv2d_4core(cmd_buf, sc));
        skip_tag = cfg.tag_act;
        skip_off = cfg.offset_skip;
    }

    // 6. Conv2 (3x3) + fused residual add: h3 -> out + skip
    Conv2dConfig c2 = cfg.conv2;
    c2.N = cfg.N; c2.IH = cfg.H; c2.IW = cfg.W; c2.IC = cfg.OC; c2.OC = cfg.OC;
    c2.input_is_nchw = true; c2.output_is_nchw = true;
    c2.tag_in = cfg.tag_act; c2.offset_in = cfg.offset_h3;
    c2.tag_out = out_tag; c2.offset_out = cfg.offset_out;
    c2.fuse_residual = true;
    c2.tag_residual = skip_tag; c2.offset_residual = skip_off;
    c2.post_act = DiffusionActKind::None;
    c2.emit_end_barrier = cfg.emit_end_barrier; c2.barrier_msg_id = cfg.barrier_msg_id;
    peak = std::max(peak, emit_conv2d_4core(cmd_buf, c2));

    return peak;
}

// ============================================================================
// 11. emit_elemwise_bin_4core (Add / Mul, same-shape or row-broadcast)
// ============================================================================

uint32_t emit_elemwise_bin_4core(MultiCoreCmdBuffer& cmd_buf, const ElemwiseBin2dConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0) {
        throw std::invalid_argument("ElemwiseBin2dConfig: M and N must be > 0");
    }
    const int bcast_modes = (cfg.b_broadcast_row ? 1 : 0) +
                            (cfg.b_broadcast_col ? 1 : 0) +
                            (cfg.b_broadcast_scalar ? 1 : 0);
    if (bcast_modes > 1) {
        throw std::invalid_argument("ElemwiseBin2dConfig: broadcast modes are mutually exclusive");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_balanced(cfg.M, num_cores, m_start, m_len);
    const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);
    const uint32_t w_tile = std::min<uint32_t>(cfg.N, 1024u);

    auto b_shape_for = [&](uint32_t tm, uint32_t& br, uint32_t& bw) {
        if (cfg.b_broadcast_scalar) { br = 1u; bw = 1u; }
        else if (cfg.b_broadcast_row) { br = 1u; bw = w_tile; }
        else if (cfg.b_broadcast_col) { br = tm; bw = 1u; }
        else { br = tm; bw = w_tile; }
    };

    auto calc_lmem = [&](uint32_t tm) -> uint32_t {
        uint32_t used = lmem_tensor_bytes(tm, w_tile, TiuPrec::Bf16) +
                        lmem_tensor_bytes(tm, w_tile, TiuPrec::Fp32);
        uint32_t br = 1u, bw = 1u;
        b_shape_for(tm, br, bw);
        used += lmem_tensor_bytes(br, bw, TiuPrec::Fp32);
        if (!cfg.b_is_fp32) used += lmem_tensor_bytes(br, bw, TiuPrec::Bf16);
        if (cfg.b_broadcast_row) used += lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Fp32);
        if (cfg.b_broadcast_scalar) used += lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32);
        if (cfg.b_apply_sigmoid) used += 5u * lmem_tensor_bytes(br, bw, TiuPrec::Fp32);
        return used;
    };

    uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 64u);
    while (tm_cap > 16u && calc_lmem(tm_cap) > kLaneSize) tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    while (tm_cap > 1u && calc_lmem(tm_cap) > kLaneSize) tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_bf = alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Bf16));
    const uint32_t a_f  = alloc(lmem_tensor_bytes(tm_cap, w_tile, TiuPrec::Fp32));
    uint32_t br_cap = 1u, bw_cap = 1u;
    b_shape_for(tm_cap, br_cap, bw_cap);
    const uint32_t b_bf = (!cfg.b_is_fp32) ? alloc(lmem_tensor_bytes(br_cap, bw_cap, TiuPrec::Bf16)) : 0u;
    const uint32_t b_f  = alloc(lmem_tensor_bytes(br_cap, bw_cap, TiuPrec::Fp32));
    const uint32_t b_bc = cfg.b_broadcast_row
                              ? alloc(lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Fp32))
                              : (cfg.b_broadcast_scalar ? alloc(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32)) : 0u);
    uint32_t sig_out = 0u, st0 = 0u, st1 = 0u, st2 = 0u, st3 = 0u;
    if (cfg.b_apply_sigmoid) {
        const uint32_t sb = lmem_tensor_bytes(br_cap, bw_cap, TiuPrec::Fp32);
        sig_out = alloc(sb);
        st0 = alloc(sb);
        st1 = alloc(sb);
        st2 = alloc(sb);
        st3 = alloc(sb);
    }
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_elemwise_bin_4core LMEM exceeds 256 KiB/lane");
    }

    const ArEuType ar_op = (cfg.op == DiffusionBinOp::Mul) ? ArEuType::Mul
                         : (cfg.op == DiffusionBinOp::Sub) ? ArEuType::Sub
                                                           : ArEuType::Add;
    const uint64_t b_elem_bytes = cfg.b_is_fp32 ? 4ULL : 2ULL;

    auto apply_opt_b_transform = [&](CoreCmdStream& st, uint32_t br, uint32_t bw) -> uint32_t {
        uint32_t out_addr = b_f;
        if (cfg.b_apply_sigmoid) {
            emit_lmem_fp32_sigmoid(st, br, bw, b_f, sig_out, st0, st1, st2, st3);
            out_addr = sig_out;
        }
        if (cfg.b_post_scale != 1.0f) {
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, br, bw, out_addr, out_addr, f32_bits(cfg.b_post_scale));
        }
        return out_addr;
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        if (cfg.b_broadcast_scalar) {
            if (cfg.b_is_fp32) {
                st.emit_dma_tensor(make_s2l_2d(1, 1, 1, DmaFormat::Fp32, cfg.tag_b, cfg.offset_b, b_f));
            } else {
                st.emit_dma_tensor(make_s2l_2d(1, 1, 1, DmaFormat::Bf16, cfg.tag_b, cfg.offset_b, b_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, 1, b_f, b_bf);
            }
            const uint32_t b_ready = apply_opt_b_transform(st, 1u, 1u);
            emit_lane_bcast(st, TiuPrec::Fp32, 1u, b_bc, b_ready);
            for (uint32_t lm = 0; lm < m_len[c]; lm += tm_cap) {
                const uint32_t tm = std::min(tm_cap, m_len[c] - lm);
                const uint32_t row0 = m_start[c] + lm;
                for (uint32_t cw = 0; cw < cfg.N; cw += w_tile) {
                    const uint32_t tw = std::min(w_tile, cfg.N - cw);
                    const uint64_t aoff = (static_cast<uint64_t>(row0) * cfg.N + cw) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.N, DmaFormat::Bf16, cfg.tag_a, cfg.offset_a + aoff, a_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, a_f, a_bf);
                    emit_ar_bcast_scalar(st, ar_op, TiuPrec::Fp32, tm, tw, a_f, a_f, b_bc);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, a_bf, a_f);
                    st.emit_dma_tensor(make_l2s_2d(tm, tw, cfg.N, DmaFormat::Bf16, a_bf, cfg.tag_out, cfg.offset_out + aoff));
                }
            }
        } else if (cfg.b_broadcast_col) {
            for (uint32_t lm = 0; lm < m_len[c]; lm += tm_cap) {
                const uint32_t tm = std::min(tm_cap, m_len[c] - lm);
                const uint32_t row0 = m_start[c] + lm;
                const uint64_t boff = static_cast<uint64_t>(row0) * b_elem_bytes;
                if (cfg.b_is_fp32) {
                    st.emit_dma_tensor(make_s2l_2d(tm, 1, 1, DmaFormat::Fp32, cfg.tag_b, cfg.offset_b + boff, b_f));
                } else {
                    st.emit_dma_tensor(make_s2l_2d(tm, 1, 1, DmaFormat::Bf16, cfg.tag_b, cfg.offset_b + boff, b_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, 1, b_f, b_bf);
                }
                const uint32_t b_ready = apply_opt_b_transform(st, tm, 1u);
                for (uint32_t cw = 0; cw < cfg.N; cw += w_tile) {
                    const uint32_t tw = std::min(w_tile, cfg.N - cw);
                    const uint64_t aoff = (static_cast<uint64_t>(row0) * cfg.N + cw) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.N, DmaFormat::Bf16, cfg.tag_a, cfg.offset_a + aoff, a_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, a_f, a_bf);
                    emit_ar_bcast_w(st, ar_op, TiuPrec::Fp32, tm, tw, a_f, a_f, b_ready);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, a_bf, a_f);
                    st.emit_dma_tensor(make_l2s_2d(tm, tw, cfg.N, DmaFormat::Bf16, a_bf, cfg.tag_out, cfg.offset_out + aoff));
                }
            }
        } else {
            for (uint32_t cw = 0; cw < cfg.N; cw += w_tile) {
                const uint32_t tw = std::min(w_tile, cfg.N - cw);
                if (cfg.b_broadcast_row) {
                    const uint64_t boff = static_cast<uint64_t>(cw) * b_elem_bytes;
                    if (cfg.b_is_fp32) {
                        st.emit_dma_tensor(make_s2l_2d(1, tw, cfg.N, DmaFormat::Fp32, cfg.tag_b, cfg.offset_b + boff, b_f));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(1, tw, cfg.N, DmaFormat::Bf16, cfg.tag_b, cfg.offset_b + boff, b_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, tw, b_f, b_bf);
                    }
                    const uint32_t b_ready = apply_opt_b_transform(st, 1u, tw);
                    emit_lane_bcast(st, TiuPrec::Fp32, tw, b_bc, b_ready);
                }
                for (uint32_t lm = 0; lm < m_len[c]; lm += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, m_len[c] - lm);
                    const uint32_t row0 = m_start[c] + lm;
                    const uint64_t aoff = (static_cast<uint64_t>(row0) * cfg.N + cw) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.N, DmaFormat::Bf16, cfg.tag_a, cfg.offset_a + aoff, a_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, a_f, a_bf);
                    if (cfg.b_broadcast_row) {
                        emit_ar_bcast_c(st, ar_op, TiuPrec::Fp32, tm, tw, a_f, a_f, b_bc);
                    } else {
                        const uint64_t boff = (static_cast<uint64_t>(row0) * cfg.N + cw) * b_elem_bytes;
                        if (cfg.b_is_fp32) {
                            st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.N, DmaFormat::Fp32, cfg.tag_b, cfg.offset_b + boff, b_f));
                        } else {
                            st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.N, DmaFormat::Bf16, cfg.tag_b, cfg.offset_b + boff, b_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, b_f, b_bf);
                        }
                        const uint32_t b_ready = apply_opt_b_transform(st, tm, tw);
                        emit_ar_bin(st, ar_op, TiuPrec::Fp32, tm, tw, a_f, a_f, b_ready);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, a_bf, a_f);
                    st.emit_dma_tensor(make_l2s_2d(tm, tw, cfg.N, DmaFormat::Bf16, a_bf, cfg.tag_out, cfg.offset_out + aoff));
                }
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// 12. emit_scale_4core: out = bf16([sigmoid(]fp32(in)[)] * scale + bias)
// ============================================================================

uint32_t emit_scale_4core(MultiCoreCmdBuffer& cmd_buf, const Scale2dConfig& cfg) {
    if (cfg.rows == 0 || cfg.cols == 0) {
        throw std::invalid_argument("Scale2dConfig: rows and cols must be > 0");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum] = {0}, r_len[kCoreNum] = {0};
    partition_balanced(cfg.rows, num_cores, r_start, r_len);
    const uint32_t max_r = *std::max_element(r_len, r_len + num_cores);
    const uint32_t w_tile = std::min<uint32_t>(cfg.cols, 1024u);

    auto calc_lmem = [&](uint32_t tr) -> uint32_t {
        uint32_t used = lmem_tensor_bytes(tr, w_tile, TiuPrec::Bf16) +
                        lmem_tensor_bytes(tr, w_tile, TiuPrec::Fp32);
        if (cfg.apply_sigmoid) used += 5u * lmem_tensor_bytes(tr, w_tile, TiuPrec::Fp32);
        return used;
    };
    uint32_t tr_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_r), 64u);
    while (tr_cap > 16u && calc_lmem(tr_cap) > kLaneSize) tr_cap = std::max<uint32_t>(16u, tr_cap / 2u);
    while (tr_cap > 1u && calc_lmem(tr_cap) > kLaneSize) tr_cap = std::max<uint32_t>(1u, tr_cap / 2u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32));
    uint32_t sig_out = 0u, st0 = 0u, st1 = 0u, st2 = 0u, st3 = 0u;
    if (cfg.apply_sigmoid) {
        const uint32_t sb = lmem_tensor_bytes(tr_cap, w_tile, TiuPrec::Fp32);
        sig_out = alloc(sb);
        st0 = alloc(sb);
        st1 = alloc(sb);
        st2 = alloc(sb);
        st3 = alloc(sb);
    }
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_scale_4core LMEM exceeds 256 KiB/lane");
    }

    const bool do_scale = (cfg.scale != 1.0f);
    const bool do_bias = (cfg.bias != 0.0f);
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (r_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t lr = 0; lr < r_len[c]; lr += tr_cap) {
            const uint32_t tr = std::min(tr_cap, r_len[c] - lr);
            const uint32_t row0 = r_start[c] + lr;
            for (uint32_t cw = 0; cw < cfg.cols; cw += w_tile) {
                const uint32_t tw = std::min(w_tile, cfg.cols - cw);
                const uint64_t boff = (static_cast<uint64_t>(row0) * cfg.cols + cw) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tr, tw, cfg.cols, DmaFormat::Bf16, cfg.tag_in, cfg.offset_in + boff, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, tw, x_f, x_bf);
                uint32_t val_f = x_f;
                if (cfg.apply_sigmoid) {
                    emit_lmem_fp32_sigmoid(st, tr, tw, x_f, sig_out, st0, st1, st2, st3);
                    val_f = sig_out;
                }
                if (do_scale) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tr, tw, val_f, val_f, f32_bits(cfg.scale));
                }
                if (do_bias) {
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tr, tw, val_f, val_f, f32_bits(cfg.bias));
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tr, tw, x_bf, val_f);
                st.emit_dma_tensor(make_l2s_2d(tr, tw, cfg.cols, DmaFormat::Bf16, x_bf, cfg.tag_out, cfg.offset_out + boff));
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// 13. emit_transpose_hsd_4core: [B, H, S, D] <-> [B, S, H, D] (4-Core GDMA)
// ============================================================================

uint32_t emit_transpose_hsd_4core(MultiCoreCmdBuffer& cmd_buf, const TransposeHsdConfig& cfg) {
    if (cfg.B == 0 || cfg.H == 0 || cfg.S == 0 || cfg.D == 0 || cfg.D > UINT16_MAX) {
        throw std::invalid_argument("TransposeHsdConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    // Shard along H when H >= num_cores, else shard along S
    const bool shard_h = (cfg.H >= num_cores);
    uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
    partition_balanced(shard_h ? cfg.H : cfg.S, num_cores, p_start, p_len);

    const uint64_t batch_elems = static_cast<uint64_t>(cfg.H) * cfg.S * cfg.D;
    const uint32_t max_tile = 32768u;
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (p_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t h0_c = shard_h ? p_start[c] : 0u;
        const uint32_t h_cnt = shard_h ? p_len[c] : cfg.H;
        const uint32_t s0_c = shard_h ? 0u : p_start[c];
        const uint32_t s_cnt = shard_h ? cfg.S : p_len[c];

        for (uint32_t b = 0; b < cfg.B; ++b) {
            const uint64_t b_off = static_cast<uint64_t>(b) * batch_elems * 2ULL;
            for (uint32_t lh = 0; lh < h_cnt; lh += max_tile) {
                const uint32_t th = std::min(max_tile, h_cnt - lh);
                const uint32_t h_abs = h0_c + lh;
                for (uint32_t ls = 0; ls < s_cnt; ls += max_tile) {
                    const uint32_t ts = std::min(max_tile, s_cnt - ls);
                    const uint32_t s_abs = s0_c + ls;
                    DmaTensorDesc d;
                    d.stride_enable = 1;
                    d.src_data_format = DmaFormat::Bf16;
                    d.src_nsize = 1;
                    d.src_csize = static_cast<uint16_t>(th);
                    d.src_hsize = static_cast<uint16_t>(ts);
                    d.src_wsize = static_cast<uint16_t>(cfg.D);
                    d.dst_nsize = 1;
                    d.dst_csize = static_cast<uint16_t>(th);
                    d.dst_hsize = static_cast<uint16_t>(ts);
                    d.dst_wsize = static_cast<uint16_t>(cfg.D);

                    const uint64_t hsd_off = (static_cast<uint64_t>(h_abs) * cfg.S + s_abs) * cfg.D * 2ULL;
                    const uint64_t shd_off = (static_cast<uint64_t>(s_abs) * cfg.H + h_abs) * cfg.D * 2ULL;
                    if (cfg.hsd_to_shd) {
                        d.src_nstride = th * cfg.S * cfg.D;
                        d.src_cstride = cfg.S * cfg.D;
                        d.src_hstride = cfg.D;
                        d.src_wstride = 1;
                        d.dst_nstride = th * cfg.D;
                        d.dst_cstride = cfg.D;
                        d.dst_hstride = cfg.H * cfg.D;
                        d.dst_wstride = 1;
                        d.src_addr = make_tagged_addr(cfg.tag_in, cfg.offset_in + b_off + hsd_off);
                        d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + b_off + shd_off);
                    } else {
                        d.src_nstride = th * cfg.D;
                        d.src_cstride = cfg.D;
                        d.src_hstride = cfg.H * cfg.D;
                        d.src_wstride = 1;
                        d.dst_nstride = th * cfg.S * cfg.D;
                        d.dst_cstride = cfg.S * cfg.D;
                        d.dst_hstride = cfg.D;
                        d.dst_wstride = 1;
                        d.src_addr = make_tagged_addr(cfg.tag_in, cfg.offset_in + b_off + shd_off);
                        d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + b_off + hsd_off);
                    }
                    st.emit_dma_tensor(d);
                }
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

// ============================================================================
// 14. emit_concat_dim2_4core: [N, C1, H, W] + [N, C2, H, W] -> [N, C1+C2, H, W]
// ============================================================================

uint32_t emit_concat_dim2_4core(MultiCoreCmdBuffer& cmd_buf, const ConcatDim2Config& cfg) {
    if (cfg.N == 0 || cfg.C1 == 0 || cfg.C2 == 0 || cfg.H == 0 || cfg.W == 0) {
        throw std::invalid_argument("ConcatDim2Config: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t HW = cfg.H * cfg.W;
    const uint32_t C_out = cfg.C1 + cfg.C2;

    auto emit_copy_block = [&](uint8_t src_tag, uint64_t src_base, uint32_t C_src, uint32_t dst_c_off) {
        uint32_t nc_start[kCoreNum] = {0}, nc_len[kCoreNum] = {0};
        partition_balanced(cfg.N * C_src, num_cores, nc_start, nc_len);
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (nc_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            uint32_t idx = nc_start[c];
            uint32_t rem = nc_len[c];
            while (rem > 0) {
                const uint32_t n_idx = idx / C_src;
                const uint32_t c_idx = idx % C_src;
                const uint32_t take = std::min(rem, C_src - c_idx);
                const uint64_t s_off = (static_cast<uint64_t>(n_idx) * C_src + c_idx) * HW * 2ULL;
                const uint64_t d_off = (static_cast<uint64_t>(n_idx) * C_out + dst_c_off + c_idx) * HW * 2ULL;
                const uint32_t total_rows = take * cfg.H;
                const uint32_t max_h = 32768u;
                for (uint32_t r = 0; r < total_rows; r += max_h) {
                    const uint32_t tr = std::min(max_h, total_rows - r);
                    const uint64_t r_off = static_cast<uint64_t>(r) * cfg.W * 2ULL;
                    DmaTensorDesc d;
                    d.stride_enable = 1;
                    d.src_data_format = DmaFormat::Bf16;
                    d.src_nsize = 1; d.src_csize = 1; d.src_hsize = static_cast<uint16_t>(tr); d.src_wsize = static_cast<uint16_t>(cfg.W);
                    d.src_nstride = tr * cfg.W; d.src_cstride = tr * cfg.W; d.src_hstride = cfg.W; d.src_wstride = 1;
                    d.dst_nsize = 1; d.dst_csize = 1; d.dst_hsize = static_cast<uint16_t>(tr); d.dst_wsize = static_cast<uint16_t>(cfg.W);
                    d.dst_nstride = tr * cfg.W; d.dst_cstride = tr * cfg.W; d.dst_hstride = cfg.W; d.dst_wstride = 1;
                    d.src_addr = make_tagged_addr(src_tag, src_base + s_off + r_off);
                    d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + d_off + r_off);
                    st.emit_dma_tensor(d);
                }
                idx += take;
                rem -= take;
            }
        }
    };

    emit_copy_block(cfg.tag_a, cfg.offset_a, cfg.C1, 0u);
    emit_copy_block(cfg.tag_b, cfg.offset_b, cfg.C2, cfg.C1);
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

// ============================================================================
// 15. emit_concat_dim0_4core: [rows, W1] + [rows, W2] -> [rows, W1+W2] (BF16)
// ============================================================================

uint32_t emit_concat_dim0_4core(MultiCoreCmdBuffer& cmd_buf, const ConcatDim0Config& cfg) {
    if (cfg.rows == 0 || cfg.W1 == 0 || cfg.W2 == 0 || cfg.W1 > 65535u || cfg.W2 > 65535u) {
        throw std::invalid_argument("ConcatDim0Config: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t W_out = cfg.W1 + cfg.W2;

    uint32_t r_start[kCoreNum] = {0}, r_len[kCoreNum] = {0};
    partition_balanced(cfg.rows, num_cores, r_start, r_len);

    auto emit_half = [&](CoreCmdStream& st, uint8_t src_tag, uint64_t src_base,
                         uint32_t W_src, uint32_t src_stride, uint32_t dst_col_off, uint32_t row0, uint32_t nrows) {
        const uint32_t s_stride = (src_stride > 0u) ? src_stride : W_src;
        constexpr uint32_t kMaxH = 32768u;
        for (uint32_t r = 0; r < nrows; r += kMaxH) {
            const uint32_t tr = std::min(kMaxH, nrows - r);
            const uint64_t s_off = static_cast<uint64_t>(row0 + r) * s_stride * 2ULL;
            const uint64_t d_off = (static_cast<uint64_t>(row0 + r) * W_out + dst_col_off) * 2ULL;
            DmaTensorDesc d;
            d.stride_enable = 1;
            d.src_data_format = DmaFormat::Bf16;
            d.src_nsize = 1; d.src_csize = 1;
            d.src_hsize = static_cast<uint16_t>(tr); d.src_wsize = static_cast<uint16_t>(W_src);
            d.src_nstride = tr * s_stride; d.src_cstride = tr * s_stride; d.src_hstride = s_stride; d.src_wstride = 1;
            d.dst_nsize = 1; d.dst_csize = 1;
            d.dst_hsize = static_cast<uint16_t>(tr); d.dst_wsize = static_cast<uint16_t>(W_src);
            d.dst_nstride = tr * W_out; d.dst_cstride = tr * W_out; d.dst_hstride = W_out; d.dst_wstride = 1;
            d.src_addr = make_tagged_addr(src_tag, src_base + s_off);
            d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + d_off);
            st.emit_dma_tensor(d);
        }
    };

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (r_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        emit_half(st, cfg.tag_a, cfg.offset_a, cfg.W1, cfg.src_stride_a, 0u, r_start[c], r_len[c]);
        emit_half(st, cfg.tag_b, cfg.offset_b, cfg.W2, cfg.src_stride_b, cfg.W1, r_start[c], r_len[c]);
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

uint32_t emit_strided_copy_2d_4core(MultiCoreCmdBuffer& cmd_buf, const StridedCopy2dConfig& cfg) {
    if (cfg.rows == 0 || cfg.cols == 0 || cfg.cols > 65535u || cfg.src_row_stride < cfg.cols) {
        throw std::invalid_argument("StridedCopy2dConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum] = {0}, r_len[kCoreNum] = {0};
    partition_balanced(cfg.rows, num_cores, r_start, r_len);

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (r_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        constexpr uint32_t kMaxH = 32768u;
        for (uint32_t r = 0; r < r_len[c]; r += kMaxH) {
            const uint32_t tr = std::min(kMaxH, r_len[c] - r);
            const uint64_t s_off = static_cast<uint64_t>(r_start[c] + r) * cfg.src_row_stride * 2ULL;
            const uint64_t d_off = static_cast<uint64_t>(r_start[c] + r) * cfg.cols * 2ULL;
            DmaTensorDesc d;
            d.stride_enable = 1;
            d.src_data_format = DmaFormat::Bf16;
            d.src_nsize = 1; d.src_csize = 1;
            d.src_hsize = static_cast<uint16_t>(tr); d.src_wsize = static_cast<uint16_t>(cfg.cols);
            d.src_nstride = tr * cfg.src_row_stride; d.src_cstride = tr * cfg.src_row_stride;
            d.src_hstride = cfg.src_row_stride; d.src_wstride = 1;
            d.dst_nsize = 1; d.dst_csize = 1;
            d.dst_hsize = static_cast<uint16_t>(tr); d.dst_wsize = static_cast<uint16_t>(cfg.cols);
            d.dst_nstride = tr * cfg.cols; d.dst_cstride = tr * cfg.cols;
            d.dst_hstride = cfg.cols; d.dst_wstride = 1;
            d.src_addr = make_tagged_addr(cfg.tag_in, cfg.offset_in + s_off);
            d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + d_off);
            st.emit_dma_tensor(d);
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

uint32_t emit_ddr_zero_rect_4core(MultiCoreCmdBuffer& cmd_buf, const DdrZeroRectConfig& cfg) {
    if (cfg.rows == 0 || cfg.cols == 0 || cfg.cols > 65535u) {
        throw std::invalid_argument("DdrZeroRectConfig: invalid dimensions");
    }
    const uint32_t stride = (cfg.dst_row_stride > 0u) ? cfg.dst_row_stride : cfg.cols;
    if (stride < cfg.cols) {
        throw std::invalid_argument("DdrZeroRectConfig: dst_row_stride < cols");
    }
    const uint32_t eb = elem_bytes(cfg.fmt);
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum] = {0}, r_len[kCoreNum] = {0};
    partition_balanced(cfg.rows, num_cores, r_start, r_len);
    constexpr uint32_t kMaxH = 32768u;
    for (uint32_t core = 0; core < num_cores; ++core) {
        if (r_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        for (uint32_t hr = 0; hr < r_len[core]; hr += kMaxH) {
            const uint32_t th = std::min(kMaxH, r_len[core] - hr);
            const uint64_t off = cfg.offset_out + static_cast<uint64_t>(r_start[core] + hr) * stride * eb;
            st.emit_dma_tensor(make_ddr_fill_const_2d(th, cfg.cols, stride, cfg.fmt, 0u, cfg.tag_out, off));
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

uint32_t emit_strided_copy_4d_4core(MultiCoreCmdBuffer& cmd_buf, const StridedCopy4dConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.H == 0 || cfg.W == 0 || cfg.W > 65535u) {
        throw std::invalid_argument("StridedCopy4dConfig: invalid dimensions");
    }
    const uint32_t eb = elem_bytes(cfg.fmt);
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t NC = cfg.N * cfg.C;
    constexpr uint32_t kMaxH = 32768u;

    auto emit_plane_h_range = [&](CoreCmdStream& st, uint32_t n_idx, uint32_t c_idx,
                                  uint32_t h0, uint32_t h_len) {
        const uint64_t s_plane =
            (static_cast<uint64_t>(n_idx) * cfg.src_nstride +
             static_cast<uint64_t>(c_idx) * cfg.src_cstride) * eb;
        const uint64_t d_plane =
            (static_cast<uint64_t>(n_idx) * cfg.dst_nstride +
             static_cast<uint64_t>(c_idx) * cfg.dst_cstride) * eb;
        for (uint32_t hr = 0; hr < h_len; hr += kMaxH) {
            const uint32_t th = std::min(kMaxH, h_len - hr);
            const uint64_t s_off = s_plane + static_cast<uint64_t>(h0 + hr) * cfg.src_hstride * eb;
            const uint64_t d_off = d_plane + static_cast<uint64_t>(h0 + hr) * cfg.dst_hstride * eb;
            DmaTensorDesc d;
            d.stride_enable = 1;
            d.src_data_format = cfg.fmt;
            d.src_nsize = 1; d.src_csize = 1;
            d.src_hsize = static_cast<uint16_t>(th); d.src_wsize = static_cast<uint16_t>(cfg.W);
            d.src_nstride = th * cfg.src_hstride; d.src_cstride = th * cfg.src_hstride;
            d.src_hstride = cfg.src_hstride; d.src_wstride = 1;
            d.dst_nsize = 1; d.dst_csize = 1;
            d.dst_hsize = static_cast<uint16_t>(th); d.dst_wsize = static_cast<uint16_t>(cfg.W);
            d.dst_nstride = th * cfg.dst_hstride; d.dst_cstride = th * cfg.dst_hstride;
            d.dst_hstride = cfg.dst_hstride; d.dst_wstride = 1;
            d.src_addr = make_tagged_addr(cfg.tag_in, cfg.offset_in + s_off);
            d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + d_off);
            st.emit_dma_tensor(d);
        }
    };

    if (NC >= num_cores) {
        uint32_t nc_start[kCoreNum] = {0}, nc_len[kCoreNum] = {0};
        partition_balanced(NC, num_cores, nc_start, nc_len);
        for (uint32_t core = 0; core < num_cores; ++core) {
            if (nc_len[core] == 0) continue;
            auto& st = cmd_buf.core(core);
            for (uint32_t idx = nc_start[core]; idx < nc_start[core] + nc_len[core]; ++idx) {
                emit_plane_h_range(st, idx / cfg.C, idx % cfg.C, 0u, cfg.H);
            }
        }
    } else {
        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_balanced(cfg.H, num_cores, h_start, h_len);
        for (uint32_t core = 0; core < num_cores; ++core) {
            if (h_len[core] == 0) continue;
            auto& st = cmd_buf.core(core);
            for (uint32_t n_idx = 0; n_idx < cfg.N; ++n_idx) {
                for (uint32_t c_idx = 0; c_idx < cfg.C; ++c_idx) {
                    emit_plane_h_range(st, n_idx, c_idx, h_start[core], h_len[core]);
                }
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

uint32_t emit_cast_strided_4d_4core(MultiCoreCmdBuffer& cmd_buf, const CastStrided4dConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.H == 0 || cfg.W == 0) {
        throw std::invalid_argument("CastStrided4dConfig: invalid dimensions");
    }
    const DmaFormat src_fmt = cfg.src_is_f32 ? DmaFormat::Fp32 : DmaFormat::Bf16;
    const DmaFormat dst_fmt = cfg.src_is_f32 ? DmaFormat::Bf16 : DmaFormat::Fp32;
    const TiuPrec src_prec  = cfg.src_is_f32 ? TiuPrec::Fp32   : TiuPrec::Bf16;
    const TiuPrec dst_prec  = cfg.src_is_f32 ? TiuPrec::Bf16   : TiuPrec::Fp32;
    const uint32_t src_eb   = cfg.src_is_f32 ? 4u : 2u;
    const uint32_t dst_eb   = cfg.src_is_f32 ? 2u : 4u;

    const uint32_t w_tile_max = std::min<uint32_t>(cfg.W, 2048u);
    const uint32_t single_slice_bytes =
        lmem_tensor_bytes(kNpuNum, w_tile_max, src_prec) + lmem_tensor_bytes(kNpuNum, w_tile_max, dst_prec);
    const uint32_t max_slices = std::max<uint32_t>(1u, std::min<uint32_t>(8u, (192u * 1024u) / std::max<uint32_t>(single_slice_bytes, 64u)));
    const uint32_t row_tile_max = max_slices * kNpuNum;

    const uint32_t l_src = 0u;
    const uint32_t l_dst = lmem_tensor_bytes(row_tile_max, w_tile_max, src_prec);

    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t NC = cfg.N * cfg.C;

    auto emit_plane_h_range = [&](CoreCmdStream& st, uint32_t n_idx, uint32_t c_idx,
                                  uint32_t h0, uint32_t h_len) {
        const uint64_t s_plane =
            (static_cast<uint64_t>(n_idx) * cfg.src_nstride +
             static_cast<uint64_t>(c_idx) * cfg.src_cstride) * src_eb;
        const uint64_t d_plane =
            (static_cast<uint64_t>(n_idx) * cfg.dst_nstride +
             static_cast<uint64_t>(c_idx) * cfg.dst_cstride) * dst_eb;
        for (uint32_t hr = 0; hr < h_len; hr += row_tile_max) {
            const uint32_t tr = std::min(row_tile_max, h_len - hr);
            for (uint32_t wc = 0; wc < cfg.W; wc += w_tile_max) {
                const uint32_t tw = std::min(w_tile_max, cfg.W - wc);
                const uint64_t s_off = s_plane + (static_cast<uint64_t>(h0 + hr) * cfg.src_hstride + wc) * src_eb;
                const uint64_t d_off = d_plane + (static_cast<uint64_t>(h0 + hr) * cfg.dst_hstride + wc) * dst_eb;
                st.emit_dma_tensor(make_s2l_2d(tr, tw, cfg.src_hstride, src_fmt, cfg.tag_in, cfg.offset_in + s_off, l_src));
                emit_ar_cast(st, dst_prec, src_prec, tr, tw, l_dst, l_src);
                st.emit_dma_tensor(make_l2s_2d(tr, tw, cfg.dst_hstride, dst_fmt, l_dst, cfg.tag_out, cfg.offset_out + d_off));
            }
        }
    };

    if (NC >= num_cores) {
        uint32_t nc_start[kCoreNum] = {0}, nc_len[kCoreNum] = {0};
        partition_balanced(NC, num_cores, nc_start, nc_len);
        for (uint32_t core = 0; core < num_cores; ++core) {
            if (nc_len[core] == 0) continue;
            auto& st = cmd_buf.core(core);
            for (uint32_t idx = nc_start[core]; idx < nc_start[core] + nc_len[core]; ++idx) {
                emit_plane_h_range(st, idx / cfg.C, idx % cfg.C, 0u, cfg.H);
            }
        }
    } else {
        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_balanced(cfg.H, num_cores, h_start, h_len);
        for (uint32_t core = 0; core < num_cores; ++core) {
            if (h_len[core] == 0) continue;
            auto& st = cmd_buf.core(core);
            for (uint32_t n_idx = 0; n_idx < cfg.N; ++n_idx) {
                for (uint32_t c_idx = 0; c_idx < cfg.C; ++c_idx) {
                    emit_plane_h_range(st, n_idx, c_idx, h_start[core], h_len[core]);
                }
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

uint32_t emit_pad_reflect_1d_4core(MultiCoreCmdBuffer& cmd_buf, const PadReflect1dConfig& cfg) {
    if (cfg.rows == 0 || cfg.L_in == 0 || cfg.pad_left >= cfg.L_in || cfg.pad_right >= cfg.L_in) {
        throw std::invalid_argument("PadReflect1dConfig: invalid dimensions or pad >= L_in");
    }
    const uint32_t L_out = cfg.L_in + cfg.pad_left + cfg.pad_right;
    if (cfg.L_in > 65535u || L_out > 65535u) {
        throw std::invalid_argument("PadReflect1dConfig: L_in/L_out exceeds 65535");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum] = {0}, r_len[kCoreNum] = {0};
    partition_balanced(cfg.rows, num_cores, r_start, r_len);
    constexpr uint32_t kMaxH = 32768u;

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (r_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t r = 0; r < r_len[c]; r += kMaxH) {
            const uint32_t tr = std::min(kMaxH, r_len[c] - r);
            const uint64_t row_base_in = static_cast<uint64_t>(r_start[c] + r) * cfg.L_in;
            const uint64_t row_base_out = static_cast<uint64_t>(r_start[c] + r) * L_out;
            auto emit_slice = [&](uint32_t src_col, uint32_t dst_col, uint32_t w) {
                DmaTensorDesc d;
                d.stride_enable = 1;
                d.src_data_format = DmaFormat::Bf16;
                d.src_nsize = 1; d.src_csize = 1;
                d.src_hsize = static_cast<uint16_t>(tr); d.src_wsize = static_cast<uint16_t>(w);
                d.src_nstride = tr * cfg.L_in; d.src_cstride = tr * cfg.L_in;
                d.src_hstride = cfg.L_in; d.src_wstride = 1;
                d.dst_nsize = 1; d.dst_csize = 1;
                d.dst_hsize = static_cast<uint16_t>(tr); d.dst_wsize = static_cast<uint16_t>(w);
                d.dst_nstride = tr * L_out; d.dst_cstride = tr * L_out;
                d.dst_hstride = L_out; d.dst_wstride = 1;
                d.src_addr = make_tagged_addr(cfg.tag_in, cfg.offset_in + (row_base_in + src_col) * 2ULL);
                d.dst_addr = make_tagged_addr(cfg.tag_out, cfg.offset_out + (row_base_out + dst_col) * 2ULL);
                st.emit_dma_tensor(d);
            };
            // Center copy
            emit_slice(0u, cfg.pad_left, cfg.L_in);
            // Left reflect: dst[j] = src[pad_left - j]
            for (uint32_t j = 0; j < cfg.pad_left; ++j) {
                emit_slice(cfg.pad_left - j, j, 1u);
            }
            // Right reflect: dst[pad_left + L_in + j] = src[L_in - 2 - j]
            for (uint32_t j = 0; j < cfg.pad_right; ++j) {
                emit_slice(cfg.L_in - 2u - j, cfg.pad_left + cfg.L_in + j, 1u);
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return 0u;
}

uint32_t emit_avg_pool_1d_4core(MultiCoreCmdBuffer& cmd_buf, const AvgPool1dConfig& cfg) {
    if (cfg.C == 0 || cfg.L_in == 0 || cfg.kernel == 0 || cfg.stride == 0 ||
        cfg.L_in < cfg.kernel || cfg.kernel > 256u) {
        throw std::invalid_argument("AvgPool1dConfig: invalid dimensions");
    }
    const uint32_t L_out = (cfg.L_in - cfg.kernel) / cfg.stride + 1u;
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t c_start[kCoreNum] = {0}, c_len[kCoreNum] = {0};
    partition_balanced(cfg.C, num_cores, c_start, c_len);
    const uint32_t max_c = *std::max_element(c_len, c_len + num_cores);

    const uint32_t tc_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_c), 64u);
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf   = alloc(lmem_tensor_bytes(tc_cap, cfg.kernel, TiuPrec::Bf16));
    const uint32_t x_f    = alloc(lmem_tensor_bytes(tc_cap, cfg.kernel, TiuPrec::Fp32));
    const uint32_t sum_f  = alloc(lmem_tensor_bytes(tc_cap, 1u, TiuPrec::Fp32));
    const uint32_t out_bf = alloc(lmem_tensor_bytes(tc_cap, 1u, TiuPrec::Bf16));
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_avg_pool_1d_4core LMEM exceeds 256 KiB/lane");
    }
    const uint32_t inv_k_bits = f32_bits(1.0f / static_cast<float>(cfg.kernel));

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (c_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        for (uint32_t lc = 0; lc < c_len[core]; lc += tc_cap) {
            const uint32_t tc = std::min(tc_cap, c_len[core] - lc);
            const uint32_t c0 = c_start[core] + lc;
            for (uint32_t o = 0; o < L_out; ++o) {
                const uint64_t in_off = (static_cast<uint64_t>(c0) * cfg.L_in +
                                         static_cast<uint64_t>(o) * cfg.stride) * 2ULL;
                const uint64_t out_off = (static_cast<uint64_t>(c0) * L_out + o) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tc, cfg.kernel, cfg.L_in, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + in_off, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, cfg.kernel, x_f, x_bf);
                if (cfg.kernel == 1u) {
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, 1u, out_bf, x_f);
                } else {
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tc, cfg.kernel, sum_f, x_f);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1u, sum_f, sum_f, inv_k_bits);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, 1u, out_bf, sum_f);
                }
                st.emit_dma_tensor(make_l2s_2d(tc, 1u, L_out, DmaFormat::Bf16,
                                               out_bf, cfg.tag_out, cfg.offset_out + out_off));
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

uint32_t emit_relpos_bd_prep_4core(MultiCoreCmdBuffer& cmd_buf, const RelPosBdPrepConfig& cfg) {
    if (cfg.S_q == 0 || cfg.S_kv == 0 || cfg.Tp == 0 || cfg.S_pad < cfg.S_kv ||
        cfg.n_heads == 0 || cfg.head_dim == 0 || (cfg.head_dim % 8u) != 0 || cfg.head_dim > 256u) {
        throw std::invalid_argument("RelPosBdPrepConfig: invalid dimensions");
    }
    if (cfg.apply_rel_shift && cfg.Tp < cfg.S_q + cfg.S_kv - 1u) {
        throw std::invalid_argument("RelPosBdPrepConfig: Tp too small for rel_shift");
    }
    if (!cfg.apply_rel_shift && cfg.Tp != cfg.S_kv) {
        throw std::invalid_argument("RelPosBdPrepConfig: Tp must equal S_kv without rel_shift");
    }
    const uint32_t D = cfg.head_dim;
    const uint32_t H = cfg.n_heads * D;
    const uint32_t B_q = 64u;
    const uint32_t B_p = 64u;

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t q_bf   = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t q_f32  = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t qu_f32 = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t qv_bf  = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t pu_1   = alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
    const uint32_t pv_1   = alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
    const uint32_t pu_bc  = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t pv_bc  = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t p_bf   = alloc(lmem_tensor_bytes(B_p, D, TiuPrec::Bf16));
    const uint32_t bd_f32 = alloc(lmem_tensor_bytes(B_q, B_p, TiuPrec::Fp32));
    const uint32_t km_1   = alloc(lmem_tensor_bytes(1, B_p, TiuPrec::Fp32));
    const uint32_t km_bc  = alloc(lmem_tensor_bytes(B_q, B_p, TiuPrec::Fp32));

    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
    partition_balanced(cfg.n_heads, num_cores, h_start, h_len);

    if (cfg.init_zero_tmask) {
        cmd_buf.core(0).emit_dma_tensor(make_ddr_fill_const_2d(1, 64, 64, DmaFormat::Fp32, 0u,
                                                               cfg.tag_scratch, cfg.offset_zero_tmask));
    }

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (h_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        const uint64_t core_raw_off =
            cfg.offset_raw_scratch + static_cast<uint64_t>(core) * B_q * cfg.Tp * 4ULL;

        for (uint32_t h = h_start[core]; h < h_start[core] + h_len[core]; ++h) {
            if (cfg.S_pad > cfg.S_kv) {
                const uint64_t pad_off =
                    cfg.offset_out_bd + (static_cast<uint64_t>(h) * cfg.S_q * cfg.S_pad + cfg.S_kv) * 4ULL;
                st.emit_dma_tensor(make_ddr_fill_const_2d(cfg.S_q, cfg.S_pad - cfg.S_kv, cfg.S_pad,
                                                          DmaFormat::Fp32, f32_bits(-1e9f), cfg.tag_scratch, pad_off));
            }
            if (cfg.has_pos_bias) {
                const uint64_t hb_off = static_cast<uint64_t>(h) * D * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_aux, cfg.offset_pos_u + hb_off, pu_1));
                st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_aux, cfg.offset_pos_v + hb_off, pv_1));
                emit_lane_bcast(st, TiuPrec::Fp32, D, pu_bc, pu_1);
                emit_lane_bcast(st, TiuPrec::Fp32, D, pv_bc, pv_1);
            }

            for (uint32_t q0 = 0; q0 < cfg.S_q; q0 += B_q) {
                const uint32_t cur_bq = std::min(B_q, cfg.S_q - q0);
                const uint64_t q_off = (static_cast<uint64_t>(q0) * H + static_cast<uint64_t>(h) * D) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cur_bq, D, H, DmaFormat::Bf16, cfg.tag_q, cfg.offset_q + q_off, q_bf));

                if (cfg.has_pos_bias) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, q_f32, q_bf);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D, qu_f32, q_f32, pu_bc);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qv_bf, qu_f32);
                    st.emit_dma_tensor(make_l2s_2d(cur_bq, D, H, DmaFormat::Bf16, qv_bf,
                                                   cfg.tag_scratch, cfg.offset_out_qu + q_off));
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D, qu_f32, q_f32, pv_bc);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qv_bf, qu_f32);
                } else {
                    st.emit_dma_tensor(make_l2s_2d(cur_bq, D, H, DmaFormat::Bf16, q_bf,
                                                   cfg.tag_scratch, cfg.offset_out_qu + q_off));
                    emit_ar_copy(st, TiuPrec::Bf16, cur_bq, D, qv_bf, q_bf);
                }

                if (!cfg.apply_rel_shift) {
                    for (uint32_t k0 = 0; k0 < cfg.S_kv; k0 += B_p) {
                        const uint32_t cur_bp = std::min(B_p, cfg.S_kv - k0);
                        const uint64_t p_off = (static_cast<uint64_t>(k0) * H + static_cast<uint64_t>(h) * D) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(cur_bp, D, H, DmaFormat::Bf16,
                                                       cfg.tag_p, cfg.offset_p + p_off, p_bf));
                        st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, cur_bp, cur_bp, D,
                                             qv_bf, p_bf, bd_f32, TiuPrec::Fp32));
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, cur_bp,
                                      bd_f32, bd_f32, f32_bits(cfg.attn_scale));
                        if (cfg.has_key_mask) {
                            if (cfg.mask_is_2d) {
                                const uint64_t m_off = (static_cast<uint64_t>(q0) * cfg.S_pad + k0) * 4ULL;
                                st.emit_dma_tensor(make_s2l_2d(cur_bq, cur_bp, cfg.S_pad, DmaFormat::Fp32,
                                                               cfg.tag_mask, cfg.offset_mask + m_off, km_bc));
                            } else {
                                st.emit_dma_tensor(make_s2l_2d(1, cur_bp, cfg.S_pad, DmaFormat::Fp32,
                                                               cfg.tag_mask, cfg.offset_mask + static_cast<uint64_t>(k0) * 4ULL, km_1));
                                emit_lane_bcast(st, TiuPrec::Fp32, cur_bp, km_bc, km_1);
                            }
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, cur_bp, bd_f32, bd_f32, km_bc);
                        }
                        const uint64_t bd_off =
                            cfg.offset_out_bd +
                            ((static_cast<uint64_t>(h) * cfg.S_q + q0) * cfg.S_pad + k0) * 4ULL;
                        st.emit_dma_tensor(make_l2s_2d(cur_bq, cur_bp, cfg.S_pad, DmaFormat::Fp32,
                                                       bd_f32, cfg.tag_scratch, bd_off));
                    }
                } else {
                    for (uint32_t p0 = 0; p0 < cfg.Tp; p0 += B_p) {
                        const uint32_t cur_bp = std::min(B_p, cfg.Tp - p0);
                        const uint64_t p_off = (static_cast<uint64_t>(p0) * H + static_cast<uint64_t>(h) * D) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(cur_bp, D, H, DmaFormat::Bf16,
                                                       cfg.tag_p, cfg.offset_p + p_off, p_bf));
                        st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, cur_bp, cur_bp, D,
                                             qv_bf, p_bf, bd_f32, TiuPrec::Fp32));
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, cur_bp,
                                      bd_f32, bd_f32, f32_bits(cfg.attn_scale));
                        st.emit_dma_tensor(make_l2s_2d(cur_bq, cur_bp, cfg.Tp, DmaFormat::Fp32,
                                                       bd_f32, cfg.tag_scratch, core_raw_off + static_cast<uint64_t>(p0) * 4ULL));
                    }
                    for (uint32_t ql = 0; ql < cur_bq; ++ql) {
                        const uint32_t q_abs = q0 + ql;
                        const uint32_t shift_col = (cfg.S_q - 1u) - q_abs;
                        const uint64_t row_raw_off =
                            core_raw_off + (static_cast<uint64_t>(ql) * cfg.Tp + shift_col) * 4ULL;
                        const uint64_t row_dst_off =
                            cfg.offset_out_bd + (static_cast<uint64_t>(h) * cfg.S_q + q_abs) * cfg.S_pad * 4ULL;
                        if (!cfg.has_key_mask) {
                            DmaTensorDesc d;
                            d.stride_enable = 1;
                            d.src_data_format = DmaFormat::Fp32;
                            d.src_nsize = 1; d.src_csize = 1; d.src_hsize = 1; d.src_wsize = static_cast<uint16_t>(cfg.S_kv);
                            d.src_nstride = cfg.S_kv; d.src_cstride = cfg.S_kv; d.src_hstride = cfg.S_kv; d.src_wstride = 1;
                            d.dst_nsize = 1; d.dst_csize = 1; d.dst_hsize = 1; d.dst_wsize = static_cast<uint16_t>(cfg.S_kv);
                            d.dst_nstride = cfg.S_kv; d.dst_cstride = cfg.S_kv; d.dst_hstride = cfg.S_kv; d.dst_wstride = 1;
                            d.src_addr = make_tagged_addr(cfg.tag_scratch, row_raw_off);
                            d.dst_addr = make_tagged_addr(cfg.tag_scratch, row_dst_off);
                            st.emit_dma_tensor(d);
                        } else {
                            for (uint32_t k0 = 0; k0 < cfg.S_kv; k0 += B_p) {
                                const uint32_t cur_bp = std::min(B_p, cfg.S_kv - k0);
                                st.emit_dma_tensor(make_s2l_2d(1, cur_bp, cfg.Tp, DmaFormat::Fp32,
                                                               cfg.tag_scratch, row_raw_off + static_cast<uint64_t>(k0) * 4ULL, km_1));
                                const uint64_t m_off = cfg.mask_is_2d
                                    ? (static_cast<uint64_t>(q_abs) * cfg.S_pad + k0) * 4ULL
                                    : static_cast<uint64_t>(k0) * 4ULL;
                                st.emit_dma_tensor(make_s2l_2d(1, cur_bp, cfg.S_pad, DmaFormat::Fp32,
                                                               cfg.tag_mask, cfg.offset_mask + m_off, bd_f32));
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1, cur_bp, km_1, km_1, bd_f32);
                                st.emit_dma_tensor(make_l2s_2d(1, cur_bp, cfg.S_pad, DmaFormat::Fp32,
                                                               km_1, cfg.tag_scratch, row_dst_off + static_cast<uint64_t>(k0) * 4ULL));
                            }
                        }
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

// ============================================================================
// Pure FP32 CPU Reference Implementations
// ============================================================================

namespace {

inline float apply_act_f32(float x, DiffusionActKind act) {
    if (act == DiffusionActKind::Silu) {
        return x / (1.0f + std::exp(-x));
    }
    if (act == DiffusionActKind::GeluTanh) {
        constexpr float kSqrt2OverPi = 0.7978845608f;
        return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
    }
    if (act == DiffusionActKind::GeluErf) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
    }
    if (act == DiffusionActKind::Relu) {
        return std::max(0.0f, x);
    }
    return x;
}

} // namespace

std::vector<float> cpu_ref_adaln_zero(const std::vector<float>& x,
                                      const float* weight, const float* bias,
                                      const float* scale, const float* shift,
                                      uint32_t M, uint32_t H,
                                      DiffusionNormKind norm_kind,
                                      float eps, bool per_token_mod) {
    std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        const float* row = x.data() + static_cast<size_t>(m) * H;
        float* dst = out.data() + static_cast<size_t>(m) * H;
        double mean = 0.0;
        if (norm_kind == DiffusionNormKind::LayerNorm) {
            for (uint32_t j = 0; j < H; ++j) mean += row[j];
            mean /= static_cast<double>(H);
        }
        double ms = 0.0;
        for (uint32_t j = 0; j < H; ++j) {
            double d = static_cast<double>(row[j]) - mean;
            ms += d * d;
        }
        double inv = 1.0 / std::sqrt(ms / static_cast<double>(H) + static_cast<double>(eps));
        const float* sc = scale ? (per_token_mod ? (scale + static_cast<size_t>(m) * H) : scale) : nullptr;
        const float* sh = shift ? (per_token_mod ? (shift + static_cast<size_t>(m) * H) : shift) : nullptr;
        for (uint32_t j = 0; j < H; ++j) {
            double v = (static_cast<double>(row[j]) - mean) * inv;
            if (weight) v *= static_cast<double>(weight[j]);
            if (bias && norm_kind == DiffusionNormKind::LayerNorm) v += static_cast<double>(bias[j]);
            if (sc) v *= (1.0 + static_cast<double>(sc[j]));
            if (sh) v += static_cast<double>(sh[j]);
            dst[j] = static_cast<float>(v);
        }
    }
    return out;
}

std::vector<float> cpu_ref_gated_residual(const std::vector<float>& residual,
                                          const std::vector<float>& x,
                                          const float* gate,
                                          uint32_t M, uint32_t H,
                                          bool apply_tanh, bool per_token_gate) {
    std::vector<float> out(static_cast<size_t>(M) * H, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        const float* g = per_token_gate ? (gate + static_cast<size_t>(m) * H) : gate;
        for (uint32_t j = 0; j < H; ++j) {
            const size_t idx = static_cast<size_t>(m) * H + j;
            float gv = apply_tanh ? std::tanh(g[j]) : g[j];
            out[idx] = residual[idx] + x[idx] * gv;
        }
    }
    return out;
}

std::vector<float> cpu_ref_multiaxis_rope(const std::vector<float>& x,
                                          const std::vector<float>& cos_tbl,
                                          const std::vector<float>& sin_tbl,
                                          uint32_t S, uint32_t n_heads,
                                          uint32_t head_dim, uint32_t rot_dim,
                                          bool interleaved) {
    const uint32_t R = (rot_dim > 0u) ? rot_dim : head_dim;
    const uint32_t half = R / 2u;
    std::vector<float> out = x;
    for (uint32_t s = 0; s < S; ++s) {
        const float* c = cos_tbl.data() + static_cast<size_t>(s) * half;
        const float* sn = sin_tbl.data() + static_cast<size_t>(s) * half;
        for (uint32_t h = 0; h < n_heads; ++h) {
            const float* src = x.data() + (static_cast<size_t>(s) * n_heads + h) * head_dim;
            float* dst = out.data() + (static_cast<size_t>(s) * n_heads + h) * head_dim;
            if (interleaved) {
                for (uint32_t i = 0; i < half; ++i) {
                    const float x0 = src[2u * i];
                    const float x1 = src[2u * i + 1u];
                    dst[2u * i]      = x0 * c[i] - x1 * sn[i];
                    dst[2u * i + 1u] = x0 * sn[i] + x1 * c[i];
                }
            } else {
                for (uint32_t i = 0; i < half; ++i) {
                    const float x0 = src[i];
                    const float x1 = src[i + half];
                    dst[i]        = x0 * c[i] - x1 * sn[i];
                    dst[i + half] = x0 * sn[i] + x1 * c[i];
                }
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_joint_attention(const std::vector<float>& q_in,
                                           const std::vector<float>& k_in,
                                           const std::vector<float>& v_in,
                                           uint32_t S_q, uint32_t S_kv,
                                           uint32_t n_heads, uint32_t n_kv_heads,
                                           uint32_t head_dim, float scale,
                                           const float* q_norm_w,
                                           const float* k_norm_w,
                                           float qk_eps,
                                           const float* q_cos,
                                           const float* q_sin,
                                           const float* k_cos,
                                           const float* k_sin,
                                           uint32_t rot_dim,
                                           bool rope_interleaved,
                                           const float* attn_mask,
                                           bool unweighted_qk_norm) {
    const uint32_t kvh = (n_kv_heads > 0u) ? n_kv_heads : n_heads;
    const uint32_t gqa = n_heads / kvh;
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    std::vector<float> q = q_in;
    std::vector<float> k = k_in;

    auto apply_rms = [&](std::vector<float>& buf, uint32_t S, uint32_t H, const float* w) {
        if (!w && !unweighted_qk_norm) return;
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t h = 0; h < H; ++h) {
                float* p = buf.data() + (static_cast<size_t>(s) * H + h) * head_dim;
                double ms = 0.0;
                for (uint32_t d = 0; d < head_dim; ++d) ms += static_cast<double>(p[d]) * p[d];
                double inv = 1.0 / std::sqrt(ms / head_dim + qk_eps);
                for (uint32_t d = 0; d < head_dim; ++d) p[d] = static_cast<float>(p[d] * inv * (w ? w[d] : 1.0f));
            }
        }
    };
    apply_rms(q, S_q, n_heads, q_norm_w);
    apply_rms(k, S_kv, kvh, k_norm_w);

    if (q_cos && q_sin) {
        const uint32_t R = (rot_dim > 0u) ? rot_dim : head_dim;
        const uint32_t half = R / 2u;
        std::vector<float> qc(q_cos, q_cos + static_cast<size_t>(S_q) * half);
        std::vector<float> qs(q_sin, q_sin + static_cast<size_t>(S_q) * half);
        q = cpu_ref_multiaxis_rope(q, qc, qs, S_q, n_heads, head_dim, R, rope_interleaved);
        const float* kc_p = k_cos ? k_cos : q_cos;
        const float* ks_p = k_sin ? k_sin : q_sin;
        std::vector<float> kc(kc_p, kc_p + static_cast<size_t>(S_kv) * half);
        std::vector<float> ks(ks_p, ks_p + static_cast<size_t>(S_kv) * half);
        k = cpu_ref_multiaxis_rope(k, kc, ks, S_kv, kvh, head_dim, R, rope_interleaved);
    }

    std::vector<float> out(static_cast<size_t>(S_q) * n_heads * head_dim, 0.0f);
    std::vector<double> scores(S_kv);
    for (uint32_t h = 0; h < n_heads; ++h) {
        const uint32_t kh = h / gqa;
        for (uint32_t sq = 0; sq < S_q; ++sq) {
            const float* qp = q.data() + (static_cast<size_t>(sq) * n_heads + h) * head_dim;
            double mx = -std::numeric_limits<double>::infinity();
            for (uint32_t sk = 0; sk < S_kv; ++sk) {
                const float* kp = k.data() + (static_cast<size_t>(sk) * kvh + kh) * head_dim;
                double dot = 0.0;
                for (uint32_t d = 0; d < head_dim; ++d) dot += static_cast<double>(qp[d]) * kp[d];
                double val = dot * sc + (attn_mask ? static_cast<double>(attn_mask[static_cast<size_t>(sq) * S_kv + sk]) : 0.0);
                scores[sk] = val;
                if (val > mx) mx = val;
            }
            double sum = 0.0;
            for (uint32_t sk = 0; sk < S_kv; ++sk) {
                scores[sk] = std::exp(scores[sk] - mx);
                sum += scores[sk];
            }
            float* op = out.data() + (static_cast<size_t>(sq) * n_heads + h) * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (uint32_t sk = 0; sk < S_kv; ++sk) {
                    const float* vp = v_in.data() + (static_cast<size_t>(sk) * kvh + kh) * head_dim;
                    acc += (scores[sk] / sum) * static_cast<double>(vp[d]);
                }
                op[d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_groupnorm_2d(const std::vector<float>& x_nchw,
                                        const float* weight, const float* bias,
                                        uint32_t N, uint32_t C, uint32_t H, uint32_t W,
                                        uint32_t num_groups, float eps,
                                        DiffusionActKind post_act) {
    const uint32_t cpg = C / num_groups;
    const uint32_t HW = H * W;
    std::vector<float> out(x_nchw.size(), 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t g = 0; g < num_groups; ++g) {
            double sum = 0.0, sq = 0.0;
            const size_t cnt = static_cast<size_t>(cpg) * HW;
            for (uint32_t lc = 0; lc < cpg; ++lc) {
                const float* p = x_nchw.data() + (static_cast<size_t>(n) * C + g * cpg + lc) * HW;
                for (uint32_t i = 0; i < HW; ++i) {
                    double v = p[i];
                    sum += v;
                    sq += v * v;
                }
            }
            double mean = sum / static_cast<double>(cnt);
            double var = std::max(0.0, sq / static_cast<double>(cnt) - mean * mean);
            double inv = 1.0 / std::sqrt(var + static_cast<double>(eps));
            for (uint32_t lc = 0; lc < cpg; ++lc) {
                const uint32_t ch = g * cpg + lc;
                const float* p = x_nchw.data() + (static_cast<size_t>(n) * C + ch) * HW;
                float* d = out.data() + (static_cast<size_t>(n) * C + ch) * HW;
                const double gw = weight ? static_cast<double>(weight[ch]) : 1.0;
                const double gb = bias ? static_cast<double>(bias[ch]) : 0.0;
                for (uint32_t i = 0; i < HW; ++i) {
                    float v = static_cast<float>((static_cast<double>(p[i]) - mean) * inv * gw + gb);
                    d[i] = apply_act_f32(v, post_act);
                }
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_conv2d_nchw(const std::vector<float>& x_nchw,
                                       const std::vector<float>& w_ggml,
                                       const float* bias,
                                       uint32_t N, uint32_t IC, uint32_t IH, uint32_t IW,
                                       uint32_t OC, uint32_t KH, uint32_t KW,
                                       uint32_t stride_h, uint32_t stride_w,
                                       uint32_t pad_top, uint32_t pad_bottom,
                                       uint32_t pad_left, uint32_t pad_right,
                                       uint32_t dil_h, uint32_t dil_w,
                                       const float* residual_nchw,
                                       DiffusionActKind post_act) {
    const uint32_t OH = calc_conv2d_out_dim(IH, KH, stride_h, pad_top, pad_bottom, dil_h);
    const uint32_t OW = calc_conv2d_out_dim(IW, KW, stride_w, pad_left, pad_right, dil_w);
    std::vector<float> out(static_cast<size_t>(N) * OC * OH * OW, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t oc = 0; oc < OC; ++oc) {
            for (uint32_t oh = 0; oh < OH; ++oh) {
                for (uint32_t ow = 0; ow < OW; ++ow) {
                    double acc = bias ? static_cast<double>(bias[oc]) : 0.0;
                    for (uint32_t ic = 0; ic < IC; ++ic) {
                        for (uint32_t ky = 0; ky < KH; ++ky) {
                            const int32_t ih = static_cast<int32_t>(oh * stride_h + ky * dil_h) - static_cast<int32_t>(pad_top);
                            if (ih < 0 || ih >= static_cast<int32_t>(IH)) continue;
                            for (uint32_t kx = 0; kx < KW; ++kx) {
                                const int32_t iw = static_cast<int32_t>(ow * stride_w + kx * dil_w) - static_cast<int32_t>(pad_left);
                                if (iw < 0 || iw >= static_cast<int32_t>(IW)) continue;
                                const size_t x_idx = (((static_cast<size_t>(n) * IC + ic) * IH + ih) * IW + iw);
                                const size_t w_idx = (((static_cast<size_t>(oc) * IC + ic) * KH + ky) * KW + kx);
                                acc += static_cast<double>(x_nchw[x_idx]) * static_cast<double>(w_ggml[w_idx]);
                            }
                        }
                    }
                    const size_t o_idx = (((static_cast<size_t>(n) * OC + oc) * OH + oh) * OW + ow);
                    float v = apply_act_f32(static_cast<float>(acc), post_act);
                    if (residual_nchw) v += residual_nchw[o_idx];
                    out[o_idx] = v;
                }
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_upsample_2d_nchw(const std::vector<float>& x_nchw,
                                            uint32_t N, uint32_t C,
                                            uint32_t IH, uint32_t IW,
                                            uint32_t OH, uint32_t OW,
                                            UpsampleMode2d mode,
                                            bool align_corners) {
    std::vector<float> out(static_cast<size_t>(N) * C * OH * OW, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t c = 0; c < C; ++c) {
            const float* src = x_nchw.data() + (static_cast<size_t>(n) * C + c) * IH * IW;
            float* dst = out.data() + (static_cast<size_t>(n) * C + c) * OH * OW;
            if (mode == UpsampleMode2d::Nearest) {
                for (uint32_t oh = 0; oh < OH; ++oh) {
                    const uint32_t ih = std::min(IH - 1u, (oh * IH) / OH);
                    for (uint32_t ow = 0; ow < OW; ++ow) {
                        const uint32_t iw = std::min(IW - 1u, (ow * IW) / OW);
                        dst[static_cast<size_t>(oh) * OW + ow] = src[static_cast<size_t>(ih) * IW + iw];
                    }
                }
            } else {
                for (uint32_t oh = 0; oh < OH; ++oh) {
                    float fy = align_corners
                                   ? ((OH > 1u) ? (static_cast<float>(oh) * (IH - 1u) / (OH - 1u)) : 0.0f)
                                   : ((static_cast<float>(oh) + 0.5f) * static_cast<float>(IH) / static_cast<float>(OH) - 0.5f);
                    fy = std::max(0.0f, std::min(fy, static_cast<float>(IH - 1u)));
                    uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
                    uint32_t y1 = std::min(y0 + 1u, IH - 1u);
                    float wy1 = fy - static_cast<float>(y0);
                    float wy0 = 1.0f - wy1;
                    for (uint32_t ow = 0; ow < OW; ++ow) {
                        float fx = align_corners
                                       ? ((OW > 1u) ? (static_cast<float>(ow) * (IW - 1u) / (OW - 1u)) : 0.0f)
                                       : ((static_cast<float>(ow) + 0.5f) * static_cast<float>(IW) / static_cast<float>(OW) - 0.5f);
                        fx = std::max(0.0f, std::min(fx, static_cast<float>(IW - 1u)));
                        uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
                        uint32_t x1 = std::min(x0 + 1u, IW - 1u);
                        float wx1 = fx - static_cast<float>(x0);
                        float wx0 = 1.0f - wx1;
                        float v00 = src[static_cast<size_t>(y0) * IW + x0];
                        float v01 = src[static_cast<size_t>(y0) * IW + x1];
                        float v10 = src[static_cast<size_t>(y1) * IW + x0];
                        float v11 = src[static_cast<size_t>(y1) * IW + x1];
                        dst[static_cast<size_t>(oh) * OW + ow] =
                            wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
                    }
                }
            }
        }
    }
    return out;
}

// ============================================================================
// 13. 1/2/4-Core Generic 1D Convolution (NCL [N, IC, L_in] -> [N, OC, L_out])
// ============================================================================

AudioConv1dScratchPlan plan_audio_conv1d_scratch(const AudioConv1dConfig& cfg) {
    AudioConv1dScratchPlan sp;
    sp.L_out = calc_conv2d_out_dim(cfg.L_in, cfg.K, cfg.stride, cfg.pad_left, cfg.pad_right, cfg.dil);
    sp.k_raw = cfg.K * cfg.IC;
    sp.k_pad = align_up(sp.k_raw, 16u);
    sp.oc_pad = align_up(cfg.OC, 16u);
    sp.skip_im2col = (cfg.K == 1u && cfg.stride == 1u && cfg.pad_left == 0u &&
                      cfg.pad_right == 0u && cfg.dil == 1u);
    const uint32_t ic_nlc = sp.skip_im2col ? sp.k_pad : cfg.IC;
    sp.nlc_in_bytes = align_up_sz(static_cast<size_t>(cfg.N) * cfg.L_in * ic_nlc * 2u, 256u);
    sp.nlc_out_bytes = align_up_sz(static_cast<size_t>(cfg.N) * sp.L_out * sp.oc_pad * 2u, 256u);
    if (sp.skip_im2col) {
        sp.tile_ol = sp.L_out;
        sp.im2col_bytes = 0;
    } else {
        const size_t row_bytes = static_cast<size_t>(sp.k_pad) * 2u;
        const uint32_t max_rows = std::max<uint32_t>(
            64u, static_cast<uint32_t>(std::min<size_t>(4096u, (16ULL << 20) / std::max<size_t>(row_bytes, 1u))));
        sp.tile_ol = std::min<uint32_t>(std::max<uint32_t>(1u, sp.L_out), max_rows);
        sp.im2col_bytes = align_up_sz(static_cast<size_t>(sp.tile_ol) * row_bytes, 256u);
    }
    sp.total_scratch_bytes = sp.nlc_in_bytes + sp.im2col_bytes + sp.nlc_out_bytes;
    return sp;
}

uint32_t emit_audio_conv1d_4core(MultiCoreCmdBuffer& cmd_buf, const AudioConv1dConfig& cfg) {
    const auto sp = plan_audio_conv1d_scratch(cfg);
    if (cfg.N == 0 || cfg.IC == 0 || cfg.OC == 0 || cfg.K == 0 || sp.L_out == 0) {
        throw std::invalid_argument("AudioConv1dConfig: invalid dimensions");
    }

    uint32_t peak_lmem = 0;
    const uint16_t end_slot = static_cast<uint16_t>(cfg.barrier_msg_id % 20u);
    uint32_t msg_seq = static_cast<uint32_t>(end_slot) + 1u;
    auto next_msg = [&]() -> uint16_t {
        uint16_t slot = static_cast<uint16_t>(msg_seq++ % 20u);
        if (slot == end_slot) slot = static_cast<uint16_t>(msg_seq++ % 20u);
        return static_cast<uint16_t>(0x18u + slot);
    };

    const uint32_t ic_nlc = sp.skip_im2col ? sp.k_pad : cfg.IC;
    const uint32_t num_cores = cmd_buf.num_cores();

    // Step 1: NCL [N, IC, L_in] -> NLC [N, L_in, ic_nlc]
    {
        LayoutTransform2dConfig lt;
        lt.N = cfg.N; lt.C = cfg.IC; lt.C_padded = ic_nlc;
        lt.H = 1u; lt.W = cfg.L_in;
        lt.nchw_to_nhwc = true;
        lt.tag_in = cfg.tag_in; lt.offset_in = cfg.offset_in;
        lt.tag_out = cfg.tag_scratch; lt.offset_out = cfg.offset_nlc_in;
        lt.emit_end_barrier = true; lt.barrier_msg_id = next_msg();
        peak_lmem = std::max(peak_lmem, emit_layout_transform_2d_4core(cmd_buf, lt));
    }

    // Step 2: Per-batch tiled 1D IM2COL + 4-core BF16 GEMM (M-sharded when L_out dominates OC!)
    const bool has_any_pad = (cfg.pad_left > 0u || cfg.pad_right > 0u || sp.k_pad > sp.k_raw);
    const bool prefer_m_shard = (num_cores > 1u &&
                                 (sp.oc_pad <= 64u || sp.L_out >= 4u * sp.oc_pad));

    for (uint32_t n = 0; n < cfg.N; ++n) {
        const uint64_t n_in_off = cfg.offset_nlc_in + static_cast<uint64_t>(n) * cfg.L_in * ic_nlc * 2ULL;
        const uint64_t n_out_off = cfg.offset_nlc_out + static_cast<uint64_t>(n) * sp.L_out * sp.oc_pad * 2ULL;

        if (sp.skip_im2col) {
            // Chunk L_out in <= 16384 blocks if huge, or run directly (M-sharded when OC small)
            const bool use_m = prefer_m_shard && (sp.L_out >= num_cores);
            std::array<uint32_t, kCoreNum> m_rows = {0, 0, 0, 0};
            if (use_m) {
                uint32_t r0[kCoreNum] = {0}, rlen[kCoreNum] = {0};
                partition_balanced(sp.L_out, num_cores, r0, rlen);
                for (uint32_t c = 0; c < num_cores; ++c) m_rows[c] = rlen[c];
            }
            Bf16MatMulConfig mm;
            mm.M = sp.L_out; mm.K = sp.k_pad; mm.N = sp.oc_pad;
            mm.tag_input = cfg.tag_scratch; mm.offset_input = n_in_off;
            mm.tag_output = cfg.tag_scratch; mm.offset_output = n_out_off;
            mm.tag_weight = cfg.tag_weight; mm.offset_weight = cfg.offset_weight;
            mm.has_bias = cfg.has_bias;
            mm.tag_bias = cfg.tag_bias; mm.offset_bias = cfg.offset_bias;
            mm.emit_barriers = false;
            mm.shard_m = use_m;
            mm.core_m_rows = m_rows;
            peak_lmem = std::max(peak_lmem, emit_bf16_matmul_4core(cmd_buf, mm));
            cmd_buf.emit_all_cores_barrier(next_msg());
        } else {
            uint32_t prev_cur_ol = 0;
            bool need_batch_end_barrier = false;
            for (uint32_t ol0 = 0; ol0 < sp.L_out; ol0 += sp.tile_ol) {
                const uint32_t cur_ol = std::min(sp.tile_ol, sp.L_out - ol0);
                const bool tile_m_shard = prefer_m_shard && (cur_ol >= num_cores);
                if (need_batch_end_barrier && (!tile_m_shard || cur_ol != prev_cur_ol)) {
                    cmd_buf.emit_all_cores_barrier(next_msg());
                    need_batch_end_barrier = false;
                }

                uint32_t r0[kCoreNum] = {0}, rlen[kCoreNum] = {0};
                partition_balanced(cur_ol, num_cores, r0, rlen);

                for (uint32_t c = 0; c < num_cores; ++c) {
                    if (rlen[c] == 0) continue;
                    auto& st = cmd_buf.core(c);
                    const uint32_t g_ol0 = ol0 + r0[c];
                    const uint32_t g_ol1 = g_ol0 + rlen[c];

                    if (has_any_pad) {
                        const uint64_t zoff = cfg.offset_im2col + static_cast<uint64_t>(r0[c]) * sp.k_pad * 2ULL;
                        st.emit_dma_tensor(make_ddr_fill_const_2d(rlen[c], sp.k_pad, sp.k_pad, DmaFormat::Bf16,
                                                                  0u, cfg.tag_scratch, zoff));
                    }

                    for (uint32_t kx = 0; kx < cfg.K; ++kx) {
                        uint32_t v_lo = g_ol0, v_hi = g_ol1;
                        const int32_t x_bias = static_cast<int32_t>(kx * cfg.dil) - static_cast<int32_t>(cfg.pad_left);
                        while (v_lo < v_hi && static_cast<int32_t>(v_lo * cfg.stride) + x_bias < 0) ++v_lo;
                        while (v_hi > v_lo &&
                               static_cast<int32_t>((v_hi - 1u) * cfg.stride) + x_bias >= static_cast<int32_t>(cfg.L_in)) {
                            --v_hi;
                        }
                        if (v_lo >= v_hi) continue;
                        const uint32_t valid_ol = v_hi - v_lo;
                        const uint32_t il0 = static_cast<uint32_t>(static_cast<int32_t>(v_lo * cfg.stride) + x_bias);
                        const uint64_t src_off = n_in_off + static_cast<uint64_t>(il0) * ic_nlc * 2ULL;
                        const uint64_t dst_off = cfg.offset_im2col +
                            (static_cast<uint64_t>(v_lo - ol0) * sp.k_pad + static_cast<uint64_t>(kx) * cfg.IC) * 2ULL;

                        DmaTensorDesc d;
                        d.stride_enable = 1;
                        d.src_data_format = DmaFormat::Bf16;
                        d.src_nsize = 1; d.src_csize = 1;
                        d.src_hsize = static_cast<uint16_t>(valid_ol);
                        d.src_wsize = static_cast<uint16_t>(cfg.IC);
                        d.src_nstride = valid_ol * cfg.stride * ic_nlc;
                        d.src_cstride = valid_ol * cfg.stride * ic_nlc;
                        d.src_hstride = cfg.stride * ic_nlc;
                        d.src_wstride = 1;

                        d.dst_nsize = 1; d.dst_csize = 1;
                        d.dst_hsize = static_cast<uint16_t>(valid_ol);
                        d.dst_wsize = static_cast<uint16_t>(cfg.IC);
                        d.dst_nstride = valid_ol * sp.k_pad;
                        d.dst_cstride = valid_ol * sp.k_pad;
                        d.dst_hstride = sp.k_pad;
                        d.dst_wstride = 1;

                        d.src_addr = make_tagged_addr(cfg.tag_scratch, src_off);
                        d.dst_addr = make_tagged_addr(cfg.tag_scratch, dst_off);
                        st.emit_dma_tensor(d);
                    }
                }
                if (!tile_m_shard) {
                    cmd_buf.emit_all_cores_barrier(next_msg());
                }

                std::array<uint32_t, kCoreNum> m_rows = {0, 0, 0, 0};
                if (tile_m_shard) {
                    for (uint32_t c = 0; c < num_cores; ++c) m_rows[c] = rlen[c];
                }
                const uint64_t tile_out_off = n_out_off + static_cast<uint64_t>(ol0) * sp.oc_pad * 2ULL;
                Bf16MatMulConfig mm;
                mm.M = cur_ol; mm.K = sp.k_pad; mm.N = sp.oc_pad;
                mm.tag_input = cfg.tag_scratch; mm.offset_input = cfg.offset_im2col;
                mm.tag_output = cfg.tag_scratch; mm.offset_output = tile_out_off;
                mm.tag_weight = cfg.tag_weight; mm.offset_weight = cfg.offset_weight;
                mm.has_bias = cfg.has_bias;
                mm.tag_bias = cfg.tag_bias; mm.offset_bias = cfg.offset_bias;
                mm.emit_barriers = false;
                mm.shard_m = tile_m_shard;
                mm.core_m_rows = m_rows;
                peak_lmem = std::max(peak_lmem, emit_bf16_matmul_4core(cmd_buf, mm));
                if (!tile_m_shard) {
                    cmd_buf.emit_all_cores_barrier(next_msg());
                }
                prev_cur_ol = cur_ol;
                need_batch_end_barrier = tile_m_shard;
            }
            if (need_batch_end_barrier) {
                cmd_buf.emit_all_cores_barrier(next_msg());
            }
        }
    }

    // Step 3: NLC [N, L_out, oc_pad] -> NCL [N, OC, L_out]
    {
        LayoutTransform2dConfig lt;
        lt.N = cfg.N; lt.C = cfg.OC; lt.C_padded = sp.oc_pad;
        lt.H = 1u; lt.W = sp.L_out;
        lt.nchw_to_nhwc = false;
        lt.tag_in = cfg.tag_scratch; lt.offset_in = cfg.offset_nlc_out;
        lt.tag_out = cfg.tag_out; lt.offset_out = cfg.offset_out;
        lt.emit_end_barrier = cfg.clamp_output ? true : cfg.emit_end_barrier;
        lt.barrier_msg_id = cfg.clamp_output ? next_msg() : cfg.barrier_msg_id;
        peak_lmem = std::max(peak_lmem, emit_layout_transform_2d_4core(cmd_buf, lt));
    }

    // Step 4: Optional in-place output clamp [clamp_min, clamp_max] on [N*OC, L_out]
    if (cfg.clamp_output) {
        const uint32_t total_rows = cfg.N * cfg.OC;
        const uint32_t w_tile = std::min<uint32_t>(sp.L_out, 1024u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_bf = alloc(lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Bf16));
        const uint32_t x_f  = alloc(lmem_tensor_bytes(kNpuNum, w_tile, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        const bool shard_w = (total_rows < num_cores && sp.L_out >= num_cores);
        uint32_t s0[kCoreNum] = {0}, slen[kCoreNum] = {0};
        partition_balanced(shard_w ? sp.L_out : total_rows, num_cores, s0, slen);
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (slen[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            const uint32_t r_beg = shard_w ? 0u : s0[c];
            const uint32_t r_end = shard_w ? total_rows : (s0[c] + slen[c]);
            const uint32_t w_beg = shard_w ? s0[c] : 0u;
            const uint32_t w_end = shard_w ? (s0[c] + slen[c]) : sp.L_out;
            for (uint32_t r = r_beg; r < r_end; r += kNpuNum) {
                const uint32_t tr = std::min<uint32_t>(kNpuNum, r_end - r);
                for (uint32_t w = w_beg; w < w_end; w += w_tile) {
                    const uint32_t tw = std::min<uint32_t>(w_tile, w_end - w);
                    const uint64_t off = cfg.offset_out + (static_cast<uint64_t>(r) * sp.L_out + w) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tr, tw, sp.L_out, DmaFormat::Bf16, cfg.tag_out, off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, tw, x_f, x_bf);
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tr, tw, x_f, x_f, f32_bits(cfg.clamp_min));
                    emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tr, tw, x_f, x_f, f32_bits(cfg.clamp_max));
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tr, tw, x_bf, x_f);
                    st.emit_dma_tensor(make_l2s_2d(tr, tw, sp.L_out, DmaFormat::Bf16, x_bf, cfg.tag_out, off));
                }
            }
        }
        if (cfg.emit_end_barrier) {
            cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
        }
    }
    return peak_lmem;
}

// ============================================================================
// 14. 1/2/4-Core Generic 1D Transposed Convolution via Polyphase Decomposition
// ============================================================================

ConvTranspose1dScratchPlan plan_conv_transpose_1d_scratch(const ConvTranspose1dConfig& cfg) {
    ConvTranspose1dScratchPlan sp;
    if (cfg.L_in == 0 || cfg.K == 0 || cfg.stride == 0 || cfg.IC == 0 || cfg.OC == 0) return sp;
    sp.L_raw = (cfg.L_in - 1u) * cfg.stride + cfg.K;
    if (cfg.crop_left + cfg.crop_right >= sp.L_raw) return sp;
    sp.L_out = sp.L_raw - cfg.crop_left - cfg.crop_right;
    sp.M_sub = (cfg.K + cfg.stride - 1u) / cfg.stride;
    sp.Q = cfg.L_in + sp.M_sub - 1u;
    sp.k_pad = align_up(sp.M_sub * cfg.IC, 16u);
    sp.oc_total_pad = align_up(cfg.OC * cfg.stride, 16u);
    const size_t in_row_bytes = static_cast<size_t>(sp.k_pad) * 2u;
    const size_t out_row_bytes = static_cast<size_t>(sp.oc_total_pad) * 2u;
    const uint32_t max_q = std::max<uint32_t>(
        64u, static_cast<uint32_t>(std::min<size_t>(
                 4096u, (16ULL << 20) / std::max<size_t>(in_row_bytes + out_row_bytes, 1u))));
    sp.tile_q = std::min<uint32_t>(std::max<uint32_t>(1u, sp.Q), max_q);
    sp.nlc_in_bytes = align_up_sz(static_cast<size_t>(cfg.N) * cfg.L_in * cfg.IC * 2u, 256u);
    sp.poly_in_bytes = align_up_sz(static_cast<size_t>(sp.tile_q) * in_row_bytes, 256u);
    sp.poly_out_bytes = align_up_sz(static_cast<size_t>(sp.tile_q) * out_row_bytes, 256u);
    sp.total_scratch_bytes = sp.nlc_in_bytes + sp.poly_in_bytes + sp.poly_out_bytes;
    return sp;
}

void repack_conv_transpose_1d_weight_f32_to_bf16(const float* src_ggml,
                                                 uint32_t K, uint32_t OC, uint32_t IC,
                                                 uint32_t stride, uint32_t k_pad,
                                                 uint32_t oc_total_pad,
                                                 std::vector<uint16_t>& out_bf16) {
    out_bf16.assign(static_cast<size_t>(oc_total_pad) * k_pad, 0u);
    const uint32_t M_sub = (K + stride - 1u) / stride;
    for (uint32_t co = 0; co < OC; ++co) {
        for (uint32_t r = 0; r < stride; ++r) {
            uint16_t* dst_row = out_bf16.data() + static_cast<size_t>(co * stride + r) * k_pad;
            for (uint32_t m = 0; m < M_sub; ++m) {
                const uint32_t k_idx = r + m * stride;
                if (k_idx >= K) continue;
                for (uint32_t ci = 0; ci < IC; ++ci) {
                    const float wv = src_ggml[(static_cast<size_t>(ci) * OC + co) * K + k_idx];
                    dst_row[m * IC + ci] = f32_to_bf16(wv);
                }
            }
        }
    }
}

uint32_t emit_conv_transpose_1d_4core(MultiCoreCmdBuffer& cmd_buf, const ConvTranspose1dConfig& cfg) {
    const auto sp = plan_conv_transpose_1d_scratch(cfg);
    if (cfg.N == 0 || sp.L_out == 0 || sp.Q == 0) {
        throw std::invalid_argument("ConvTranspose1dConfig: invalid dimensions");
    }

    uint32_t peak_lmem = 0;
    const uint16_t end_slot = static_cast<uint16_t>(cfg.barrier_msg_id % 20u);
    uint32_t msg_seq = static_cast<uint32_t>(end_slot) + 1u;
    auto next_msg = [&]() -> uint16_t {
        uint16_t slot = static_cast<uint16_t>(msg_seq++ % 20u);
        if (slot == end_slot) slot = static_cast<uint16_t>(msg_seq++ % 20u);
        return static_cast<uint16_t>(0x18u + slot);
    };

    const uint32_t num_cores = cmd_buf.num_cores();

    // Step 1: NCL [N, IC, L_in] -> NLC [N, L_in, IC]
    {
        LayoutTransform2dConfig lt;
        lt.N = cfg.N; lt.C = cfg.IC; lt.C_padded = cfg.IC;
        lt.H = 1u; lt.W = cfg.L_in;
        lt.nchw_to_nhwc = true;
        lt.tag_in = cfg.tag_in; lt.offset_in = cfg.offset_in;
        lt.tag_out = cfg.tag_scratch; lt.offset_out = cfg.offset_nlc_in;
        lt.emit_end_barrier = true; lt.barrier_msg_id = next_msg();
        peak_lmem = std::max(peak_lmem, emit_layout_transform_2d_4core(cmd_buf, lt));
    }

    const uint32_t crop_lo = cfg.crop_left;
    const uint32_t crop_hi = cfg.crop_left + sp.L_out;
    const bool prefer_m_shard = (num_cores > 1u &&
                                 (sp.oc_total_pad <= 64u || sp.Q >= 4u * sp.oc_total_pad));

    for (uint32_t n = 0; n < cfg.N; ++n) {
        const uint64_t n_in_off = cfg.offset_nlc_in + static_cast<uint64_t>(n) * cfg.L_in * cfg.IC * 2ULL;
        const uint64_t n_out_off = cfg.offset_out + static_cast<uint64_t>(n) * cfg.OC * sp.L_out * 2ULL;

        for (uint32_t q0 = 0; q0 < sp.Q; q0 += sp.tile_q) {
            const uint32_t cur_q = std::min(sp.tile_q, sp.Q - q0);
            const bool tile_m_shard = prefer_m_shard && (cur_q >= num_cores);

            uint32_t r0[kCoreNum] = {0}, rlen[kCoreNum] = {0};
            partition_balanced(cur_q, num_cores, r0, rlen);

            // Step 2a: Polyphase 1D input shift into poly_in [cur_q, k_pad]
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (rlen[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                const uint32_t g_q0 = q0 + r0[c];
                const uint32_t g_q1 = g_q0 + rlen[c];

                // Zero-fill entire slice (NaN-proof for edge m shifts & k_pad tail)
                st.emit_dma_tensor(make_ddr_fill_const_2d(
                    rlen[c], sp.k_pad, sp.k_pad, DmaFormat::Bf16, 0u,
                    cfg.tag_scratch, cfg.offset_poly_in + static_cast<uint64_t>(r0[c]) * sp.k_pad * 2ULL));

                for (uint32_t m = 0; m < sp.M_sub; ++m) {
                    const uint32_t v_lo = std::max(g_q0, m);
                    const uint32_t v_hi = std::min(g_q1, cfg.L_in + m);
                    if (v_lo >= v_hi) continue;
                    const uint32_t valid_q = v_hi - v_lo;
                    const uint32_t src_t0 = v_lo - m;
                    const uint64_t src_off = n_in_off + static_cast<uint64_t>(src_t0) * cfg.IC * 2ULL;
                    const uint64_t dst_off = cfg.offset_poly_in +
                        (static_cast<uint64_t>(v_lo - q0) * sp.k_pad + static_cast<uint64_t>(m) * cfg.IC) * 2ULL;

                    DmaTensorDesc d;
                    d.stride_enable = 1;
                    d.src_data_format = DmaFormat::Bf16;
                    d.src_nsize = 1; d.src_csize = 1;
                    d.src_hsize = static_cast<uint16_t>(valid_q);
                    d.src_wsize = static_cast<uint16_t>(cfg.IC);
                    d.src_nstride = valid_q * cfg.IC;
                    d.src_cstride = valid_q * cfg.IC;
                    d.src_hstride = cfg.IC;
                    d.src_wstride = 1;

                    d.dst_nsize = 1; d.dst_csize = 1;
                    d.dst_hsize = static_cast<uint16_t>(valid_q);
                    d.dst_wsize = static_cast<uint16_t>(cfg.IC);
                    d.dst_nstride = valid_q * sp.k_pad;
                    d.dst_cstride = valid_q * sp.k_pad;
                    d.dst_hstride = sp.k_pad;
                    d.dst_wstride = 1;

                    d.src_addr = make_tagged_addr(cfg.tag_scratch, src_off);
                    d.dst_addr = make_tagged_addr(cfg.tag_scratch, dst_off);
                    st.emit_dma_tensor(d);
                }
            }
            if (!tile_m_shard) {
                cmd_buf.emit_all_cores_barrier(next_msg());
            }

            // Step 2b: Polyphase BF16 GEMM [cur_q, k_pad] @ [oc_total_pad, k_pad]^T + fused bias
            std::array<uint32_t, kCoreNum> m_rows = {0, 0, 0, 0};
            if (tile_m_shard) {
                for (uint32_t c = 0; c < num_cores; ++c) m_rows[c] = rlen[c];
            }
            Bf16MatMulConfig mm;
            mm.M = cur_q; mm.K = sp.k_pad; mm.N = sp.oc_total_pad;
            mm.tag_input = cfg.tag_scratch; mm.offset_input = cfg.offset_poly_in;
            mm.tag_output = cfg.tag_scratch; mm.offset_output = cfg.offset_poly_out;
            mm.tag_weight = cfg.tag_weight; mm.offset_weight = cfg.offset_weight;
            mm.has_bias = cfg.has_bias;
            mm.tag_bias = cfg.tag_bias; mm.offset_bias = cfg.offset_bias;
            mm.emit_barriers = false;
            mm.shard_m = tile_m_shard;
            mm.core_m_rows = m_rows;
            peak_lmem = std::max(peak_lmem, emit_bf16_matmul_4core(cmd_buf, mm));
            if (!tile_m_shard) {
                cmd_buf.emit_all_cores_barrier(next_msg());
            }

            // Step 2c: 4-core 3D strided GDMA rearrange [cur_q, OC, stride] -> cropped NCL [OC, L_out]
            for (uint32_t c = 0; c < num_cores; ++c) {
                if (rlen[c] == 0) continue;
                auto& st = cmd_buf.core(c);
                const uint32_t g_q0 = q0 + r0[c];
                const uint32_t g_q1 = g_q0 + rlen[c];

                // Partition [g_q0, g_q1) into: partial left q's, full interior [full_lo, full_hi), partial right q's
                const uint32_t full_lo = std::min(g_q1, std::max(g_q0, (crop_lo + cfg.stride - 1u) / cfg.stride));
                const uint32_t full_hi = std::max(full_lo, std::min(g_q1, crop_hi / cfg.stride));

                auto emit_partial_q = [&](uint32_t q) {
                    const uint32_t raw_lo = q * cfg.stride;
                    const uint32_t raw_hi = raw_lo + cfg.stride;
                    const uint32_t eff_lo = std::max(raw_lo, crop_lo);
                    const uint32_t eff_hi = std::min(raw_hi, crop_hi);
                    if (eff_lo >= eff_hi) return;
                    const uint32_t r_start = eff_lo - raw_lo;
                    const uint32_t r_cnt = eff_hi - eff_lo;
                    const uint32_t dst_l = eff_lo - crop_lo;
                    DmaTensorDesc d;
                    d.stride_enable = 1;
                    d.src_data_format = DmaFormat::Bf16;
                    d.src_nsize = 1; d.src_csize = 1;
                    d.src_hsize = static_cast<uint16_t>(cfg.OC);
                    d.src_wsize = static_cast<uint16_t>(r_cnt);
                    d.src_nstride = cfg.OC * cfg.stride;
                    d.src_cstride = cfg.OC * cfg.stride;
                    d.src_hstride = cfg.stride;
                    d.src_wstride = 1;

                    d.dst_nsize = 1; d.dst_csize = 1;
                    d.dst_hsize = static_cast<uint16_t>(cfg.OC);
                    d.dst_wsize = static_cast<uint16_t>(r_cnt);
                    d.dst_nstride = cfg.OC * sp.L_out;
                    d.dst_cstride = cfg.OC * sp.L_out;
                    d.dst_hstride = sp.L_out;
                    d.dst_wstride = 1;

                    d.src_addr = make_tagged_addr(
                        cfg.tag_scratch,
                        cfg.offset_poly_out + (static_cast<uint64_t>(q - q0) * sp.oc_total_pad + r_start) * 2ULL);
                    d.dst_addr = make_tagged_addr(cfg.tag_out, n_out_off + static_cast<uint64_t>(dst_l) * 2ULL);
                    st.emit_dma_tensor(d);
                };

                for (uint32_t q = g_q0; q < full_lo; ++q) emit_partial_q(q);
                if (full_lo < full_hi) {
                    const uint32_t cnt = full_hi - full_lo;
                    const uint32_t dst_l0 = full_lo * cfg.stride - crop_lo;
                    DmaTensorDesc d;
                    d.stride_enable = 1;
                    d.src_data_format = DmaFormat::Bf16;
                    d.src_nsize = 1;
                    d.src_csize = static_cast<uint16_t>(cnt);
                    d.src_hsize = static_cast<uint16_t>(cfg.OC);
                    d.src_wsize = static_cast<uint16_t>(cfg.stride);
                    d.src_nstride = cnt * sp.oc_total_pad;
                    d.src_cstride = sp.oc_total_pad;
                    d.src_hstride = cfg.stride;
                    d.src_wstride = 1;

                    d.dst_nsize = 1;
                    d.dst_csize = static_cast<uint16_t>(cnt);
                    d.dst_hsize = static_cast<uint16_t>(cfg.OC);
                    d.dst_wsize = static_cast<uint16_t>(cfg.stride);
                    d.dst_nstride = cfg.OC * sp.L_out;
                    d.dst_cstride = cfg.stride;
                    d.dst_hstride = sp.L_out;
                    d.dst_wstride = 1;

                    d.src_addr = make_tagged_addr(
                        cfg.tag_scratch,
                        cfg.offset_poly_out + static_cast<uint64_t>(full_lo - q0) * sp.oc_total_pad * 2ULL);
                    d.dst_addr = make_tagged_addr(cfg.tag_out, n_out_off + static_cast<uint64_t>(dst_l0) * 2ULL);
                    st.emit_dma_tensor(d);
                }
                for (uint32_t q = full_hi; q < g_q1; ++q) emit_partial_q(q);
            }
            if (q0 + sp.tile_q < sp.Q || n + 1u < cfg.N) {
                cmd_buf.emit_all_cores_barrier(next_msg());
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 15 & 16. 1/2/4-Core Snake1D & Fused Anti-Aliased Activation1D (NCL BF16)
// ============================================================================

namespace {

// Pure FP32 LMEM Snake activation:
//   dst[r, w] = x[r, w] + sin(x[r, w] * alpha_col[r])^2 * inv_beta_col[r]
// Uses IEEE-754 magic-number round-to-nearest-even (1.5 * 2^23 = 12582912.0f) +
// 2-step Cody-Waite mod-pi reduction + 5-term Horner sin(t) on [-pi/2, pi/2] (< 1e-7 err).
void emit_lmem_fp32_snake_col(CoreCmdStream& st, uint32_t r, uint32_t w,
                              uint32_t dst, uint32_t x,
                              uint32_t alpha_col, uint32_t inv_beta_col,
                              uint32_t t0, uint32_t t1, uint32_t t2) {
    constexpr float kInvPi  = 0.31830988618379067f;
    constexpr float kMagic  = 12582912.0f;            // 1.5 * 2^23 (0x4B400000)
    constexpr float kMaxK   = 4194303.0f;             // 2^22 - 1 (exact magic-round domain)
    constexpr float kPiHi   = 3.1416015625f;          // 0x40491000 (12 trailing zero bits)
    constexpr float kPiLo   = -8.908910206761537e-6f; // pi - kPiHi
    constexpr float kC5     = -1.0f / 39916800.0f;
    constexpr float kC4     =  1.0f / 362880.0f;
    constexpr float kC3     = -1.0f / 5040.0f;
    constexpr float kC2     =  1.0f / 120.0f;
    constexpr float kC1     = -1.0f / 6.0f;

    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t0, x, alpha_col);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t1, t0, f32_bits(kInvPi));
    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, r, w, t1, t1, f32_bits(-kMaxK));
    emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, r, w, t1, t1, f32_bits(kMaxK));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, r, w, t1, t1, f32_bits(kMagic));
    emit_ar_const(st, ArEuType::Sub, TiuPrec::Fp32, r, w, t1, t1, f32_bits(kMagic));
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t1, f32_bits(kPiHi));
    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, r, w, t0, t0, t2);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t1, f32_bits(kPiLo));
    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, r, w, t0, t0, t2);

    // z = t^2; sin(t) = t * (1 + z*(c1 + z*(c2 + z*(c3 + z*(c4 + z*c5)))))
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t1, t0, t0);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t1, f32_bits(kC5));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, r, w, t2, t2, f32_bits(kC4));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t2, t1);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, r, w, t2, t2, f32_bits(kC3));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t2, t1);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, r, w, t2, t2, f32_bits(kC2));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t2, t1);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, r, w, t2, t2, f32_bits(kC1));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t2, t1);
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, r, w, t2, t2, f32_bits(1.0f));
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t2, t0);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t2, t2);
    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, r, w, t2, t2, inv_beta_col);
    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, r, w, dst, x, t2);
}

// L2L FP32 copy for r <= 16 lanes (single slice), arbitrary 4B-aligned byte offsets in LMEM.
DmaTensorDesc make_l2l_fp32_1slice(uint32_t r, uint32_t w,
                                   uint32_t src_off, uint32_t src_cstride,
                                   uint32_t dst_off, uint32_t dst_cstride) {
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Fp32;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(r);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w);
    d.src_nstride = src_cstride;
    d.src_cstride = src_cstride;
    d.src_hstride = src_cstride;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(r);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w);
    d.dst_nstride = dst_cstride;
    d.dst_cstride = dst_cstride;
    d.dst_hstride = dst_cstride;
    d.dst_wstride = 1;

    d.src_addr = make_lmem_dma_addr(src_off);
    d.dst_addr = make_lmem_dma_addr(dst_off);
    return d;
}

} // namespace

void pack_activation_1d_filters_f32(const float* up_filter_12, const float* down_filter_12,
                                    std::vector<float>& out_24) {
    out_24.resize(24u);
    for (uint32_t p = 0; p < 6u; ++p) {
        out_24[0u + p]  = 2.0f * up_filter_12[2u * p + 1u]; // w_even[p]
        out_24[6u + p]  = 2.0f * up_filter_12[2u * p];      // w_odd[p]
        out_24[12u + p] = down_filter_12[2u * p];           // dn_even[p] (multiplies a_odd)
        out_24[18u + p] = down_filter_12[2u * p + 1u];      // dn_odd[p]  (multiplies a_even)
    }
}

uint32_t emit_snake_1d_4core(MultiCoreCmdBuffer& cmd_buf, const Snake1dConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.L == 0) {
        throw std::invalid_argument("Snake1dConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t w_tile = std::min<uint32_t>(cfg.L, 1024u);
    const uint32_t r_cap = std::min<uint32_t>(cfg.C, kNpuNum);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf   = alloc(lmem_tensor_bytes(r_cap, w_tile, TiuPrec::Bf16));
    const uint32_t x_f    = alloc(lmem_tensor_bytes(r_cap, w_tile, TiuPrec::Fp32));
    const uint32_t t0     = alloc(lmem_tensor_bytes(r_cap, w_tile, TiuPrec::Fp32));
    const uint32_t t1     = alloc(lmem_tensor_bytes(r_cap, w_tile, TiuPrec::Fp32));
    const uint32_t t2     = alloc(lmem_tensor_bytes(r_cap, w_tile, TiuPrec::Fp32));
    const uint32_t al_col = alloc(lmem_tensor_bytes(r_cap, 1, TiuPrec::Fp32));
    const uint32_t ib_col = alloc(lmem_tensor_bytes(r_cap, 1, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;

    const bool shard_l = (cfg.C < num_cores * 8u && cfg.L >= num_cores * 64u);
    uint32_t s0[kCoreNum] = {0}, slen[kCoreNum] = {0};
    partition_balanced(shard_l ? cfg.L : cfg.C, num_cores, s0, slen);

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (slen[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        const uint32_t c_beg = shard_l ? 0u : s0[core];
        const uint32_t c_end = shard_l ? cfg.C : (s0[core] + slen[core]);
        const uint32_t l_beg = shard_l ? s0[core] : 0u;
        const uint32_t l_end = shard_l ? (s0[core] + slen[core]) : cfg.L;

        for (uint32_t ch = c_beg; ch < c_end; ch += r_cap) {
            const uint32_t tr = std::min(r_cap, c_end - ch);
            st.emit_dma_tensor(make_s2l_2d(tr, 1, 1, DmaFormat::Fp32,
                                           cfg.tag_aux, cfg.offset_alpha + static_cast<uint64_t>(ch) * 4ULL, al_col));
            st.emit_dma_tensor(make_s2l_2d(tr, 1, 1, DmaFormat::Fp32,
                                           cfg.tag_aux, cfg.offset_inv_beta + static_cast<uint64_t>(ch) * 4ULL, ib_col));

            for (uint32_t n = 0; n < cfg.N; ++n) {
                const uint64_t ch_base = (static_cast<uint64_t>(n) * cfg.C + ch) * cfg.L * 2ULL;
                for (uint32_t l = l_beg; l < l_end; l += w_tile) {
                    const uint32_t tl = std::min(w_tile, l_end - l);
                    const uint64_t off = ch_base + static_cast<uint64_t>(l) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tr, tl, cfg.L, DmaFormat::Bf16, cfg.tag_in, cfg.offset_in + off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, tl, x_f, x_bf);
                    emit_lmem_fp32_snake_col(st, tr, tl, x_f, x_f, al_col, ib_col, t0, t1, t2);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tr, tl, x_bf, x_f);
                    st.emit_dma_tensor(make_l2s_2d(tr, tl, cfg.L, DmaFormat::Bf16, x_bf, cfg.tag_out, cfg.offset_out + off));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_activation_1d_4core(MultiCoreCmdBuffer& cmd_buf, const Activation1dConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.L == 0) {
        throw std::invalid_argument("Activation1dConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t T_cap = std::min<uint32_t>(cfg.L, 1024u);
    const uint32_t r_cap = std::min<uint32_t>(cfg.C, kNpuNum);
    const uint32_t w_x_cap = T_cap + 12u;
    const uint32_t w_a_cap = T_cap + 6u;

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf    = alloc(lmem_tensor_bytes(r_cap, w_x_cap, TiuPrec::Bf16));
    const uint32_t xf      = alloc(lmem_tensor_bytes(r_cap, w_x_cap, TiuPrec::Fp32));
    const uint32_t t_shift = alloc(lmem_tensor_bytes(r_cap, w_a_cap, TiuPrec::Fp32));
    const uint32_t ae      = alloc(lmem_tensor_bytes(r_cap, w_a_cap, TiuPrec::Fp32));
    const uint32_t ao      = alloc(lmem_tensor_bytes(r_cap, w_a_cap, TiuPrec::Fp32));
    const uint32_t t0      = alloc(lmem_tensor_bytes(r_cap, w_a_cap, TiuPrec::Fp32));
    const uint32_t t1      = alloc(lmem_tensor_bytes(r_cap, w_a_cap, TiuPrec::Fp32));
    const uint32_t t2      = alloc(lmem_tensor_bytes(r_cap, w_a_cap, TiuPrec::Fp32));
    const uint32_t out_f   = alloc(lmem_tensor_bytes(r_cap, T_cap, TiuPrec::Fp32));
    const uint32_t out_bf  = alloc(lmem_tensor_bytes(r_cap, T_cap, TiuPrec::Bf16));
    const uint32_t al_col  = alloc(lmem_tensor_bytes(r_cap, 1, TiuPrec::Fp32));
    const uint32_t ib_col  = alloc(lmem_tensor_bytes(r_cap, 1, TiuPrec::Fp32));
    const uint32_t pad_bf  = alloc(lmem_tensor_bytes(r_cap, 1, TiuPrec::Bf16));
    const uint32_t pad_f   = alloc(lmem_tensor_bytes(r_cap, 1, TiuPrec::Fp32));
    const uint32_t pad_rep = alloc(lmem_tensor_bytes(r_cap, 16, TiuPrec::Fp32));
    const uint32_t zero16  = alloc(lmem_tensor_bytes(r_cap, 16, TiuPrec::Fp32));
    const uint32_t f_stg   = alloc(lmem_tensor_bytes(1, 1, TiuPrec::Fp32));
    uint32_t filt_bc[24];
    for (uint32_t i = 0; i < 24u; ++i) {
        filt_bc[i] = alloc(lmem_tensor_bytes(kNpuNum, 1, TiuPrec::Fp32));
    }
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("Activation1d LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    const bool shard_l = (cfg.C < num_cores * 8u && cfg.L >= num_cores * 64u);
    uint32_t s0[kCoreNum] = {0}, slen[kCoreNum] = {0};
    partition_balanced(shard_l ? cfg.L : cfg.C, num_cores, s0, slen);

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (slen[core] == 0) continue;
        auto& st = cmd_buf.core(core);

        // Preload 24 packed polyphase filter taps into lane-broadcast scalar LMEM slots
        for (uint32_t i = 0; i < 24u; ++i) {
            st.emit_dma_tensor(make_s2l_2d(1, 1, 1, DmaFormat::Fp32,
                                           cfg.tag_aux, cfg.offset_filters + static_cast<uint64_t>(i) * 4ULL, f_stg));
            emit_lane_bcast(st, TiuPrec::Fp32, 1, filt_bc[i], f_stg);
        }
        emit_ar_zero_f32(st, r_cap, 16, zero16);

        const uint32_t c_beg = shard_l ? 0u : s0[core];
        const uint32_t c_end = shard_l ? cfg.C : (s0[core] + slen[core]);
        const uint32_t l_beg = shard_l ? s0[core] : 0u;
        const uint32_t l_end = shard_l ? (s0[core] + slen[core]) : cfg.L;

        for (uint32_t ch = c_beg; ch < c_end; ch += r_cap) {
            const uint32_t tr = std::min(r_cap, c_end - ch);
            st.emit_dma_tensor(make_s2l_2d(tr, 1, 1, DmaFormat::Fp32,
                                           cfg.tag_aux, cfg.offset_alpha + static_cast<uint64_t>(ch) * 4ULL, al_col));
            st.emit_dma_tensor(make_s2l_2d(tr, 1, 1, DmaFormat::Fp32,
                                           cfg.tag_aux, cfg.offset_inv_beta + static_cast<uint64_t>(ch) * 4ULL, ib_col));

            for (uint32_t n = 0; n < cfg.N; ++n) {
                const uint64_t ch_base = (static_cast<uint64_t>(n) * cfg.C + ch) * cfg.L * 2ULL;

                for (uint32_t t_pos = l_beg; t_pos < l_end; t_pos += T_cap) {
                    const uint32_t cur_t = std::min(T_cap, l_end - t_pos);
                    const uint32_t cur_wx = cur_t + 12u;
                    const uint32_t cur_wa = cur_t + 6u;
                    const uint32_t w_eu_xf = align_up(cur_wx, prec_eu_elems(TiuPrec::Fp32));
                    const uint32_t w_eu_wa = align_up(cur_wa, prec_eu_elems(TiuPrec::Fp32));
                    const uint32_t w_eu_out = align_up(cur_t, prec_eu_elems(TiuPrec::Fp32));
                    const uint32_t w_eu_16 = align_up(16u, prec_eu_elems(TiuPrec::Fp32));

                    // 1. Load x[t_pos - 6 .. t_pos + cur_t + 6) with exact replicate padding into xf[tr, cur_wx]
                    const int64_t win_lo = static_cast<int64_t>(t_pos) - 6;
                    const int64_t win_hi = static_cast<int64_t>(t_pos + cur_t) + 6;
                    const int64_t x_lo = std::max<int64_t>(0, win_lo);
                    const int64_t x_hi = std::min<int64_t>(static_cast<int64_t>(cfg.L), win_hi);
                    const uint32_t left_pad = static_cast<uint32_t>(x_lo - win_lo);
                    const uint32_t n_valid = static_cast<uint32_t>(x_hi - x_lo);
                    const uint32_t right_pad = cur_wx - left_pad - n_valid;

                    if (left_pad == 0u && right_pad == 0u) {
                        const uint64_t x_off = ch_base + static_cast<uint64_t>(x_lo) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(tr, cur_wx, cfg.L, DmaFormat::Bf16,
                                                       cfg.tag_in, cfg.offset_in + x_off, x_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, cur_wx, xf, x_bf);
                    } else {
                        // Load valid interior into x_bf -> t0 (EU-aligned), then L2L into xf[left_pad .. left_pad+n_valid)
                        const uint64_t x_off = ch_base + static_cast<uint64_t>(x_lo) * 2ULL;
                        const uint32_t w_eu_nv = align_up(n_valid, prec_eu_elems(TiuPrec::Fp32));
                        st.emit_dma_tensor(make_s2l_2d(tr, n_valid, cfg.L, DmaFormat::Bf16,
                                                       cfg.tag_in, cfg.offset_in + x_off, x_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, n_valid, t0, x_bf);
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, n_valid, t0, w_eu_nv,
                                                                xf + left_pad * 4u, w_eu_xf));
                        if (left_pad > 0u) {
                            st.emit_dma_tensor(make_s2l_2d(tr, 1, cfg.L, DmaFormat::Bf16,
                                                           cfg.tag_in, cfg.offset_in + ch_base, pad_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, 1, pad_f, pad_bf);
                            emit_ar_bcast_w(st, ArEuType::Add, TiuPrec::Fp32, tr, left_pad, pad_rep, zero16, pad_f);
                            st.emit_dma_tensor(make_l2l_fp32_1slice(tr, left_pad, pad_rep, w_eu_16, xf, w_eu_xf));
                        }
                        if (right_pad > 0u) {
                            const uint64_t last_off = ch_base + static_cast<uint64_t>(cfg.L - 1u) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(tr, 1, cfg.L, DmaFormat::Bf16,
                                                           cfg.tag_in, cfg.offset_in + last_off, pad_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tr, 1, pad_f, pad_bf);
                            emit_ar_bcast_w(st, ArEuType::Add, TiuPrec::Fp32, tr, right_pad, pad_rep, zero16, pad_f);
                            st.emit_dma_tensor(make_l2l_fp32_1slice(tr, right_pad, pad_rep, w_eu_16,
                                                                    xf + (left_pad + n_valid) * 4u, w_eu_xf));
                        }
                    }

                    // 2. 6-tap polyphase upsample into u_even -> ae[tr, cur_wa] and u_odd -> ao[tr, cur_wa]
                    //    u_even[i] = sum_{p=0..5} xf[i + 5 - p] * w_even[p]
                    //    u_odd[i]  = sum_{p=0..5} xf[i + 6 - p] * w_odd[p]
                    for (uint32_t p = 0; p < 6u; ++p) {
                        const uint32_t sh = 5u - p;
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, cur_wa, xf + sh * 4u, w_eu_xf, t_shift, w_eu_wa));
                        if (p == 0u) {
                            emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tr, cur_wa, ae, t_shift, filt_bc[0u + p]);
                        } else {
                            emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tr, cur_wa, t0, t_shift, filt_bc[0u + p]);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tr, cur_wa, ae, ae, t0);
                        }
                    }
                    for (uint32_t p = 0; p < 6u; ++p) {
                        const uint32_t sh = 6u - p;
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, cur_wa, xf + sh * 4u, w_eu_xf, t_shift, w_eu_wa));
                        if (p == 0u) {
                            emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tr, cur_wa, ao, t_shift, filt_bc[6u + p]);
                        } else {
                            emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tr, cur_wa, t0, t_shift, filt_bc[6u + p]);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tr, cur_wa, ao, ao, t0);
                        }
                    }

                    // 3. In-LMEM FP32 SnakeBeta1D on ae and ao
                    emit_lmem_fp32_snake_col(st, tr, cur_wa, ae, ae, al_col, ib_col, t0, t1, t2);
                    emit_lmem_fp32_snake_col(st, tr, cur_wa, ao, ao, al_col, ib_col, t0, t1, t2);

                    // 4. Exact replicate-pad clamping of ae/ao at global boundaries [0, L)
                    if (t_pos < 3u) {
                        const uint32_t left_a = 3u - t_pos; // 1..3; ae[left_a] == a_even[0]
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, 1, ae + left_a * 4u, w_eu_wa, pad_f,
                                                                prec_eu_elems(TiuPrec::Fp32)));
                        emit_ar_bcast_w(st, ArEuType::Add, TiuPrec::Fp32, tr, left_a, pad_rep, zero16, pad_f);
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, left_a, pad_rep, w_eu_16, ae, w_eu_wa));
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, left_a, pad_rep, w_eu_16, ao, w_eu_wa));
                    }
                    if (t_pos + cur_t + 3u > cfg.L) {
                        const uint32_t last_a = cfg.L - 1u + 3u - t_pos; // index of L-1 in [t_pos-3 .. t_pos+cur_t+2]
                        const uint32_t right_a = cur_wa - (last_a + 1u);
                        if (right_a > 0u) {
                            st.emit_dma_tensor(make_l2l_fp32_1slice(tr, 1, ao + last_a * 4u, w_eu_wa, pad_f,
                                                                    prec_eu_elems(TiuPrec::Fp32)));
                            emit_ar_bcast_w(st, ArEuType::Add, TiuPrec::Fp32, tr, right_a, pad_rep, zero16, pad_f);
                            st.emit_dma_tensor(make_l2l_fp32_1slice(tr, right_a, pad_rep, w_eu_16,
                                                                    ae + (last_a + 1u) * 4u, w_eu_wa));
                            st.emit_dma_tensor(make_l2l_fp32_1slice(tr, right_a, pad_rep, w_eu_16,
                                                                    ao + (last_a + 1u) * 4u, w_eu_wa));
                        }
                    }

                    // 5. 12-tap stride-2 downsample into out_f[tr, cur_t]:
                    //    out[j] = sum_{p=0..5} (ao[j + p] * dn_even[p] + ae[j + p + 1] * dn_odd[p])
                    for (uint32_t p = 0; p < 6u; ++p) {
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, cur_t, ao + p * 4u, w_eu_wa, t_shift, w_eu_out));
                        if (p == 0u) {
                            emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tr, cur_t, out_f, t_shift, filt_bc[12u + p]);
                        } else {
                            emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tr, cur_t, t0, t_shift, filt_bc[12u + p]);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tr, cur_t, out_f, out_f, t0);
                        }
                        st.emit_dma_tensor(make_l2l_fp32_1slice(tr, cur_t, ae + (p + 1u) * 4u, w_eu_wa, t_shift, w_eu_out));
                        emit_ar_bcast_scalar(st, ArEuType::Mul, TiuPrec::Fp32, tr, cur_t, t0, t_shift, filt_bc[18u + p]);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tr, cur_t, out_f, out_f, t0);
                    }

                    // 6. Cast FP32 -> BF16 & store to DDR
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tr, cur_t, out_bf, out_f);
                    const uint64_t o_off = ch_base + static_cast<uint64_t>(t_pos) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(tr, cur_t, cfg.L, DmaFormat::Bf16,
                                                   out_bf, cfg.tag_out, cfg.offset_out + o_off));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

std::vector<float> cpu_ref_conv1d_ncl(const std::vector<float>& x_ncl,
                                      const std::vector<float>& w_ggml,
                                      const float* bias,
                                      uint32_t N, uint32_t IC, uint32_t L_in,
                                      uint32_t OC, uint32_t K,
                                      uint32_t stride, uint32_t pad_left, uint32_t pad_right,
                                      uint32_t dil,
                                      bool clamp_output, float clamp_min, float clamp_max) {
    const uint32_t L_out = calc_conv2d_out_dim(L_in, K, stride, pad_left, pad_right, dil);
    std::vector<float> out(static_cast<size_t>(N) * OC * L_out, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t oc = 0; oc < OC; ++oc) {
            for (uint32_t ol = 0; ol < L_out; ++ol) {
                double acc = bias ? static_cast<double>(bias[oc]) : 0.0;
                for (uint32_t ic = 0; ic < IC; ++ic) {
                    for (uint32_t kx = 0; kx < K; ++kx) {
                        const int32_t il = static_cast<int32_t>(ol * stride + kx * dil) - static_cast<int32_t>(pad_left);
                        if (il < 0 || il >= static_cast<int32_t>(L_in)) continue;
                        acc += static_cast<double>(x_ncl[(static_cast<size_t>(n) * IC + ic) * L_in + il]) *
                               static_cast<double>(w_ggml[(static_cast<size_t>(oc) * IC + ic) * K + kx]);
                    }
                }
                float v = static_cast<float>(acc);
                if (clamp_output) v = std::max(clamp_min, std::min(clamp_max, v));
                out[(static_cast<size_t>(n) * OC + oc) * L_out + ol] = v;
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_conv_transpose_1d_ncl(const std::vector<float>& x_ncl,
                                                 const std::vector<float>& w_ggml,
                                                 const float* bias,
                                                 uint32_t N, uint32_t IC, uint32_t L_in,
                                                 uint32_t OC, uint32_t K,
                                                 uint32_t stride,
                                                 uint32_t crop_left, uint32_t crop_right) {
    const uint32_t L_raw = (L_in - 1u) * stride + K;
    const uint32_t L_out = L_raw - crop_left - crop_right;
    std::vector<float> out(static_cast<size_t>(N) * OC * L_out, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        std::vector<double> raw(static_cast<size_t>(OC) * L_raw, 0.0);
        for (uint32_t ci = 0; ci < IC; ++ci) {
            for (uint32_t co = 0; co < OC; ++co) {
                for (uint32_t t = 0; t < L_in; ++t) {
                    const double xv = static_cast<double>(x_ncl[(static_cast<size_t>(n) * IC + ci) * L_in + t]);
                    for (uint32_t k = 0; k < K; ++k) {
                        raw[static_cast<size_t>(co) * L_raw + t * stride + k] +=
                            xv * static_cast<double>(w_ggml[(static_cast<size_t>(ci) * OC + co) * K + k]);
                    }
                }
            }
        }
        for (uint32_t co = 0; co < OC; ++co) {
            const double b = bias ? static_cast<double>(bias[co]) : 0.0;
            for (uint32_t l = 0; l < L_out; ++l) {
                out[(static_cast<size_t>(n) * OC + co) * L_out + l] =
                    static_cast<float>(raw[static_cast<size_t>(co) * L_raw + crop_left + l] + b);
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_snake_1d_ncl(const std::vector<float>& x_ncl,
                                        const float* alpha_eff, const float* inv_beta_eff,
                                        uint32_t N, uint32_t C, uint32_t L) {
    std::vector<float> out(static_cast<size_t>(N) * C * L, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t c = 0; c < C; ++c) {
            const double a = static_cast<double>(alpha_eff[c]);
            const double ib = static_cast<double>(inv_beta_eff[c]);
            for (uint32_t l = 0; l < L; ++l) {
                const size_t idx = (static_cast<size_t>(n) * C + c) * L + l;
                const double x = static_cast<double>(x_ncl[idx]);
                const double s = std::sin(x * a);
                out[idx] = static_cast<float>(x + s * s * ib);
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_activation_1d_ncl(const std::vector<float>& x_ncl,
                                             const float* alpha_eff, const float* inv_beta_eff,
                                             const float* up_filter_12, const float* down_filter_12,
                                             uint32_t N, uint32_t C, uint32_t L) {
    std::vector<float> out(static_cast<size_t>(N) * C * L, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t c = 0; c < C; ++c) {
            const float* src = x_ncl.data() + (static_cast<size_t>(n) * C + c) * L;
            // 1. replicate_pad(5, 5)
            std::vector<double> xp(L + 10u);
            for (uint32_t i = 0; i < L + 10u; ++i) {
                const int64_t idx = std::max<int64_t>(0, std::min<int64_t>(static_cast<int64_t>(L) - 1, static_cast<int64_t>(i) - 5));
                xp[i] = static_cast<double>(src[idx]);
            }
            // 2. depthwise_conv_transpose1d(stride=2, K=12, scale=2) + slice(15, -15) -> 2*L
            const uint32_t raw_up = (L + 10u - 1u) * 2u + 12u;
            std::vector<double> up(raw_up, 0.0);
            for (uint32_t i = 0; i < L + 10u; ++i) {
                for (uint32_t k = 0; k < 12u; ++k) {
                    up[i * 2u + k] += xp[i] * static_cast<double>(up_filter_12[k]) * 2.0;
                }
            }
            // 3. SnakeBeta1D on up[15 .. 15 + 2*L)
            const double a = static_cast<double>(alpha_eff[c]);
            const double ib = static_cast<double>(inv_beta_eff[c]);
            std::vector<double> act(2u * L);
            for (uint32_t i = 0; i < 2u * L; ++i) {
                const double v = up[15u + i];
                const double s = std::sin(v * a);
                act[i] = v + s * s * ib;
            }
            // 4. replicate_pad(5, 6) + depthwise_conv1d(stride=2, K=12)
            std::vector<double> ap(2u * L + 11u);
            for (uint32_t i = 0; i < 2u * L + 11u; ++i) {
                const int64_t idx = std::max<int64_t>(0, std::min<int64_t>(static_cast<int64_t>(2u * L) - 1, static_cast<int64_t>(i) - 5));
                ap[i] = act[static_cast<size_t>(idx)];
            }
            float* dst = out.data() + (static_cast<size_t>(n) * C + c) * L;
            for (uint32_t t = 0; t < L; ++t) {
                double acc = 0.0;
                for (uint32_t k = 0; k < 12u; ++k) {
                    acc += ap[t * 2u + k] * static_cast<double>(down_filter_12[k]);
                }
                dst[t] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

} // namespace cv84x6
