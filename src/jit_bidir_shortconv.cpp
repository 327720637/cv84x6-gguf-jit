#include "cv84x6/jit_bidir_shortconv.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace cv84x6 {

namespace {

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
    uint32_t base = M / num_cores;
    uint32_t rem = M % num_cores;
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

// 3D 16-lane load with arbitrary DDR row stride (in elements):
//   DDR [n_rows, 16, w_lane] (row stride = ddr_row_stride) -> LMEM [n_rows, 16, 1, w_lane]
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

inline void emit_ar_bin(CoreCmdStream& st, ArEuType op, TiuPrec prec,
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

inline void emit_ar_const(CoreCmdStream& st, ArEuType op, TiuPrec prec,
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

inline void emit_ar_cast(CoreCmdStream& st, TiuPrec dst_p, TiuPrec src_p,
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

inline void emit_ar_copy(CoreCmdStream& st, TiuPrec prec, uint32_t c, uint32_t w,
                         uint32_t dst, uint32_t src, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Copy;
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

inline void emit_ar_zero_f32(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t dst, uint32_t n = 1) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::And;
    a.tsk_opd_num = 2;
    a.opt_opd1_const = 1;
    a.opt_res0_prec = TiuPrec::Int32;
    a.opt_opd0_prec = TiuPrec::Int32;
    a.opt_opd1_prec = TiuPrec::Int32;
    a.res0_n = static_cast<uint16_t>(n);
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = dst;
    a.opd1_addr = 0;
    st.emit_ar(a);
}

inline void emit_ar_bcast_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                            uint32_t c, uint32_t w,
                            uint32_t dst, uint32_t s0, uint32_t s1_col, uint32_t n = 1) {
    const uint32_t eu = prec_eu_elems(prec);
    const uint32_t slices = div_up(c, kNpuNum);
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

inline void emit_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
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

inline void emit_lane_bcast(CoreCmdStream& st, TiuPrec prec, uint32_t w, uint32_t dst, uint32_t src) {
    CwBcDesc d;
    d.tsk_eu_typ = CwBcEuType::LBc;
    d.opt_res0_prec = prec;
    d.res0_c = static_cast<uint16_t>(kNpuNum);
    d.res0_w = static_cast<uint16_t>(w);
    d.res0_addr = dst;
    d.opd0_addr = src;
    st.emit_cw_bc(d);
}

inline void emit_reduce_w(CoreCmdStream& st, ReduceEuType op, TiuPrec prec,
                          uint32_t c, uint32_t w, uint32_t dst, uint32_t src, uint32_t n = 1) {
    ReduceDesc r;
    r.tsk_eu_typ = op;
    r.opt_res0_prec = prec;
    r.opt_opd0_prec = prec;
    r.res0_n = static_cast<uint16_t>(n);
    r.res0_c = static_cast<uint16_t>(c);
    r.res0_h = 1;
    r.res0_w = 1;
    r.opd0_n = static_cast<uint16_t>(n);
    r.opd0_c = static_cast<uint16_t>(c);
    r.opd0_h = 1;
    r.opd0_w = static_cast<uint16_t>(w);
    r.res0_addr = dst;
    r.opd0_addr = src;
    st.emit_reduce(r);
}

inline void emit_rsqrt_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                            uint32_t dst, uint32_t src, uint32_t n = 1) {
    SfuDesc s;
    s.tsk_eu_typ = SfuEuType::Rsqrt;
    s.opt_res0_prec = TiuPrec::Fp32;
    s.opt_opd0_prec = TiuPrec::Fp32;
    s.opd1_n = 3;
    s.res0_n = static_cast<uint16_t>(n);
    s.res0_c = static_cast<uint16_t>(c);
    s.res0_w = static_cast<uint16_t>(w);
    s.res0_addr = dst;
    s.opd0_addr = src;
    st.emit_sfu(s);
}

inline void emit_rcp_pos_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                              uint32_t dst, uint32_t src, uint32_t n = 1) {
    emit_rsqrt_fp32(st, c, w, dst, src, n);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, dst, dst, dst, n);
}

inline Mm2Desc make_mm2(Mm2EuType op, uint32_t res_c, uint32_t res_w,
                        uint32_t opd1_c, uint32_t opd1_w,
                        uint32_t opd0_addr, uint32_t opd1_addr, uint32_t res0_addr,
                        TiuPrec out_prec = TiuPrec::Bf16, bool add_result = false) {
    Mm2Desc m;
    m.tsk_eu_typ = op;
    m.opt_res0_prec = out_prec;
    m.opt_opd0_prec = TiuPrec::Bf16;
    m.opt_opd1_prec = TiuPrec::Bf16;
    m.opt_res_add = add_result ? 1 : 0;
    m.res0_c = static_cast<uint16_t>(res_c);
    m.res0_w = static_cast<uint16_t>(res_w);
    m.opd1_c = static_cast<uint16_t>(opd1_c);
    m.opd1_w = static_cast<uint16_t>(opd1_w);
    m.res0_addr = res0_addr;
    m.opd0_addr = opd0_addr;
    m.opd1_addr = opd1_addr;
    return m;
}

inline void emit_lmem_rmsnorm_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                                   uint32_t x_f32, uint32_t gamma_bc, uint32_t red_buf,
                                   bool has_weight = true) {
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

inline void emit_lmem_layernorm_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, float eps,
                                     uint32_t x_f32, uint32_t gamma_bc, uint32_t beta_bc,
                                     bool has_bias, uint32_t red_buf) {
    const float inv_w = 1.0f / static_cast<float>(w);
    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(inv_w));
    emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);

    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, c, w, red_buf, x_f32);
    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(inv_w));
    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, c, 1, red_buf, red_buf, f32_bits(eps));
    emit_rsqrt_fp32(st, c, 1, red_buf, red_buf);
    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, red_buf);

    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, gamma_bc);
    if (has_bias) {
        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, c, w, x_f32, x_f32, beta_bc);
    }
}

inline void emit_lmem_neox_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                                     uint32_t rotary_dim, uint32_t x_f32, uint32_t y_f32,
                                     uint32_t cos_addr, uint32_t sin_addr,
                                     uint32_t t0, uint32_t t1) {
    const uint32_t half = rotary_dim / 2u;
    const uint32_t half_bytes = half * 4u;
    const uint32_t slices = div_up(c, kNpuNum);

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

inline void emit_lmem_norm_rope_fp32(CoreCmdStream& st, uint32_t c, uint32_t head_dim,
                                     uint32_t rotary_dim, uint32_t x_f32, uint32_t y_f32,
                                     uint32_t cos_addr, uint32_t sin_addr,
                                     uint32_t t0, uint32_t t1) {
    const uint32_t half = rotary_dim / 2u;
    const uint32_t slices = div_up(c, kNpuNum);

    if (rotary_dim < head_dim) {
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
        a.opd0_n_str = slices * head_dim;
        a.opd0_c_str = head_dim;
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

    mul_stride2(t0, x_f32 + 4u, cos_addr);
    mul_stride2(t1, x_f32, sin_addr);
    store_stride2(ArEuType::Add, y_f32 + 4u, t0, t1);
}

inline DmaGatherDesc make_s2l_gather_weight(uint32_t tn, uint32_t row_bytes,
                                            uint64_t expert_stride, uint32_t n_experts,
                                            uint8_t tag_w, uint64_t slice_base_off,
                                            uint32_t ln_in_slice,
                                            uint32_t idx_lmem_addr, uint32_t dst_lmem,
                                            uint32_t lane_major_slice_n = 0) {
    assert((row_bytes % 4u) == 0);
    const uint32_t row_u32 = row_bytes / 4u;
    const uint32_t dst_cstr_u32 = u8_eu_stride(row_bytes) / 4u;
    if (!expert_stride || (expert_stride % 4u) != 0 || (expert_stride / 4u) > UINT16_MAX ||
        !n_experts || n_experts > UINT16_MAX) {
        throw std::invalid_argument("unrepresentable expert weight gather stride");
    }
    const uint32_t src_hstr_u32 = static_cast<uint32_t>(expert_stride / 4u);

    DmaGatherDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Int32;
    if (lane_major_slice_n > 0) {
        assert((tn % kNpuNum) == 0 && (lane_major_slice_n % kNpuNum) == 0 && (ln_in_slice % kNpuNum) == 0);
        assert((row_bytes % kEuBytes) == 0);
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

        d.dst_csize = tn;
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(row_u32);
        d.dst_cstride = dst_cstr_u32;
        d.dst_hstride = static_cast<uint16_t>(dst_cstr_u32);

        d.src_addr = make_tagged_addr(tag_w, slice_base_off + static_cast<uint64_t>(ln_in_slice) * row_bytes);
    }

    d.index_csize = 1;
    d.index_hsize = 1;
    d.index_cstride = 0;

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
    if (!expert_stride || (expert_stride % elem_b) != 0 || (expert_stride / elem_b) > UINT16_MAX ||
        !n_experts || n_experts > UINT16_MAX) {
        throw std::invalid_argument("unrepresentable expert scale gather stride");
    }
    const uint32_t src_hstr = static_cast<uint32_t>(expert_stride / elem_b);

    DmaGatherDesc d;
    d.stride_enable = 1;
    d.src_data_format = sym2b ? DmaFormat::Int16 : DmaFormat::Int32;
    if (lane_major_slice_n > 0) {
        assert((tn % kNpuNum) == 0 && (lane_major_slice_n % kNpuNum) == 0 && (ln_in_slice % kNpuNum) == 0);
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
    d.index_cstride = 0;

    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    d.index_addr = make_lmem_dma_addr(idx_lmem_addr);
    return d;
}

inline void emit_lmem_glu_act_fp32(CoreCmdStream& st, GluAct act, uint32_t c, uint32_t w,
                                   uint32_t gate_f, uint32_t up_f, uint32_t out_f,
                                   uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    if (act == GluAct::GeluTanh) {
        emit_lmem_fp32_gelu_tanh(st, c, w, gate_f, out_f, t0, t1, t2, t3);
    } else if (act == GluAct::GeluErf) {
        emit_lmem_fp32_gelu_erf(st, c, w, gate_f, out_f, t0, t1, t2, t3, t4);
    } else {
        emit_lmem_fp32_sigmoid(st, c, w, gate_f, out_f, t0, t1, t2, t3);
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_f, gate_f, out_f);
    }
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_f, out_f, up_f);
}

} // namespace

// ============================================================================
// 1. 1/2/4-Core Bidirectional Multi-Head / GQA Online FlashAttention
// ============================================================================

void plan_bidir_attention_scratch(uint32_t S, uint32_t head_dim,
                                  uint32_t& out_kv_bucket, uint32_t& out_b_kv) {
    (void)head_dim;
    out_b_kv = 64u;
    out_kv_bucket = align_up(std::max<uint32_t>(1u, S), out_b_kv);
}

uint32_t emit_bidir_attention_4core(MultiCoreCmdBuffer& cmd_buf, const BidirAttentionConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t S = cfg.S;
    const uint32_t H_q = cfg.n_heads;
    const uint32_t H_kv = cfg.n_kv_heads;
    const uint32_t D = cfg.head_dim;
    const uint32_t R = (cfg.rotary_dim > 0) ? cfg.rotary_dim : D;

    if (S == 0 || H_q == 0 || H_kv == 0 || (H_q % H_kv) != 0 ||
        D == 0 || (D % 16u) != 0 || (R % 16u) != 0 || R > D) {
        throw std::invalid_argument("BidirAttentionConfig: invalid dimensions");
    }

    const uint32_t gqa_ratio = H_q / H_kv;
    const uint32_t q_dim = H_q * D;
    const uint32_t kv_dim = H_kv * D;
    const uint32_t qkv_stride = cfg.qkv_planar ? q_dim : (q_dim + 2u * kv_dim);
    const uint32_t k_stride = cfg.qkv_planar ? kv_dim : qkv_stride;
    const uint32_t v_stride = cfg.qkv_planar ? kv_dim : qkv_stride;
    const uint64_t base_q = cfg.offset_q;
    const uint64_t base_k = cfg.qkv_planar ? cfg.offset_k : (cfg.offset_q + static_cast<uint64_t>(q_dim) * 2ULL);
    const uint64_t base_v = cfg.qkv_planar ? cfg.offset_v : (cfg.offset_q + static_cast<uint64_t>(q_dim + kv_dim) * 2ULL);
    const uint32_t half_R = R / 2u;
    const float attn_scale = (cfg.attn_scale > 0.0f)
                                 ? cfg.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(D)));

    const uint32_t kv_prefix = cfg.kv_prefix;
    const uint32_t S_kv = kv_prefix + S;
    uint32_t kv_bucket = 0, B_kv = 0;
    plan_bidir_attention_scratch(S_kv, D, kv_bucket, B_kv);
    const uint32_t num_kv_blocks = kv_bucket / B_kv;
    const bool has_tail_pad = (kv_bucket > S_kv);
    const uint64_t kv_head_stride_bytes = static_cast<uint64_t>(kv_bucket) * D * 2ULL;

    // Partition heads across cores:
    //   - When H_kv >= num_cores && H_kv % num_cores == 0: shard by KV head (0 sync between KV prep & FA!)
    //   - Otherwise: shard KV prep round-robin across cores, 1 barrier, then shard Q heads across cores.
    const bool local_kv_ownership = (H_kv >= num_cores) && ((H_kv % num_cores) == 0);
    std::vector<uint32_t> core_kv_heads[kCoreNum];
    std::vector<uint32_t> core_q_heads[kCoreNum];
    if (local_kv_ownership) {
        const uint32_t kv_per_core = H_kv / num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            for (uint32_t lk = 0; lk < kv_per_core; ++lk) {
                const uint32_t kh = c * kv_per_core + lk;
                core_kv_heads[c].push_back(kh);
                for (uint32_t g = 0; g < gqa_ratio; ++g) {
                    core_q_heads[c].push_back(kh * gqa_ratio + g);
                }
            }
        }
    } else {
        for (uint32_t kh = 0; kh < H_kv; ++kh) {
            core_kv_heads[kh % num_cores].push_back(kh);
        }
        for (uint32_t qh = 0; qh < H_q; ++qh) {
            core_q_heads[qh % num_cores].push_back(qh);
        }
    }

    const bool has_qk_norm = (cfg.qk_norm != BidirNormKind::None);
    const bool qk_ln_bias = (cfg.qk_norm == BidirNormKind::LayerNorm) && cfg.qk_norm_has_bias;

    uint32_t B_q = std::min<uint32_t>(S, 64u);
    auto calc_lmem = [&](uint32_t bq) -> uint32_t {
        uint32_t cur = 0;
        auto add = [&](uint32_t sz) { cur += align64(sz); };
        if (has_qk_norm) {
            add(lmem_tensor_bytes(1, D, TiuPrec::Fp32));
            add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)); // qnw_bc
            add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)); // knw_bc
            if (qk_ln_bias) {
                add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)); // qnb_bc
                add(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)); // knb_bc
            }
        }
        if (cfg.apply_rope) {
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32)); // cos
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32)); // sin
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32)); // rope_t0
            add(lmem_tensor_bytes(bq, half_R, TiuPrec::Fp32)); // rope_t1
        }
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));      // qk_bf
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));      // qk_f32
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));      // qk_rot
        add(2u * lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));// k_blk[2]
        add(2u * lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));// v_blk[2]
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Bf16));    // s_bf
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));    // s_f32
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));    // mask_f32
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));    // p_f32
        add(3u * lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));// exp_t[3]
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));       // o_acc
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));       // pv_bf
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));       // pv_f32
        add(9u * lmem_tensor_bytes(bq, 1, TiuPrec::Fp32));  // online softmax scalars
        return cur;
    };
    while (calc_lmem(B_q) > kLaneSize && B_q > 16u) {
        B_q = std::max<uint32_t>(16u, B_q / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t w0_addr = has_qk_norm ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t qnw_bc = has_qk_norm ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t knw_bc = has_qk_norm ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t qnb_bc = qk_ln_bias ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t knb_bc = qk_ln_bias ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;

    const uint32_t cos_addr = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;
    const uint32_t sin_addr = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;
    const uint32_t rope_t0 = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;
    const uint32_t rope_t1 = cfg.apply_rope ? alloc(lmem_tensor_bytes(B_q, half_R, TiuPrec::Fp32)) : 0u;

    const uint32_t qk_bf_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t qk_f32_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t qk_rot_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));

    const uint32_t k_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t v_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };

    const uint32_t s_bf_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Bf16));
    const uint32_t s_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t mask_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t0_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t1_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t2_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));

    const uint32_t o_acc_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
    const uint32_t pv_bf_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t pv_f32_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));

    const uint32_t col_sz = lmem_tensor_bytes(B_q, 1, TiuPrec::Fp32);
    const uint32_t m_prev_addr = alloc(col_sz);
    const uint32_t l_prev_addr = alloc(col_sz);
    const uint32_t m_blk_addr = alloc(col_sz);
    const uint32_t m_new_addr = alloc(col_sz);
    const uint32_t alpha_addr = alloc(col_sz);
    const uint32_t l_blk_addr = alloc(col_sz);
    const uint32_t col_t0_addr = alloc(col_sz);
    const uint32_t col_t1_addr = alloc(col_sz);
    const uint32_t col_t2_addr = alloc(col_sz);

    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("BidirAttention LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    auto emit_qk_norm_lmem = [&](CoreCmdStream& st, uint32_t tm, uint32_t w_bc, uint32_t b_bc) {
        if (cfg.qk_norm == BidirNormKind::RmsNorm) {
            emit_lmem_rmsnorm_fp32(st, tm, D, cfg.qk_norm_eps, qk_f32_addr, w_bc, m_blk_addr, true);
        } else if (cfg.qk_norm == BidirNormKind::LayerNorm) {
            emit_lmem_layernorm_fp32(st, tm, D, cfg.qk_norm_eps, qk_f32_addr, w_bc, b_bc, qk_ln_bias, m_blk_addr);
        }
    };

    // Load QK-Norm weights per core (once)
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (core_kv_heads[c].empty() && core_q_heads[c].empty()) continue;
        auto& st = cmd_buf.core(c);
        if (has_qk_norm) {
            st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_qk_norm_w, cfg.offset_q_norm_w, w0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, D, qnw_bc, w0_addr);
            st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_qk_norm_w, cfg.offset_k_norm_w, w0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, D, knw_bc, w0_addr);
            if (qk_ln_bias) {
                st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_qk_norm_w, cfg.offset_q_norm_b, w0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, D, qnb_bc, w0_addr);
                st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32, cfg.tag_qk_norm_w, cfg.offset_k_norm_b, w0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, D, knb_bc, w0_addr);
            }
        }
    }

    // Phase A: Prepare K_rot and V_pad into [n_kv_heads, kv_bucket, D] BF16 scratch (+ optional prefix & tail zero-fill)
    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        for (uint32_t kh : core_kv_heads[c]) {
            const uint64_t head_kv_off = static_cast<uint64_t>(kh) * kv_head_stride_bytes;
            if (kv_prefix > 0u) {
                for (uint32_t p_off = 0; p_off < kv_prefix; p_off += B_q) {
                    const uint32_t tp = std::min(B_q, kv_prefix - p_off);
                    const uint64_t st_in_off = (static_cast<uint64_t>(p_off) * kv_dim + kh * D) * 2ULL;
                    const uint64_t dst_off = head_kv_off + static_cast<uint64_t>(p_off) * D * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tp, D, kv_dim, DmaFormat::Bf16,
                                                   cfg.tag_kv_state, cfg.offset_k_state_in + st_in_off, qk_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(tp, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_act, cfg.offset_k_scratch + dst_off));
                    st.emit_dma_tensor(make_s2l_2d(tp, D, kv_dim, DmaFormat::Bf16,
                                                   cfg.tag_kv_state, cfg.offset_v_state_in + st_in_off, qk_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(tp, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_act, cfg.offset_v_scratch + dst_off));
                }
            }
            for (uint32_t m_off = 0; m_off < S; m_off += B_q) {
                const uint32_t tm = std::min(B_q, S - m_off);
                const uint64_t k_in_off = (static_cast<uint64_t>(m_off) * k_stride + kh * D) * 2ULL;
                const uint64_t v_in_off = (static_cast<uint64_t>(m_off) * v_stride + kh * D) * 2ULL;
                const uint64_t kv_dst_off = head_kv_off + static_cast<uint64_t>(kv_prefix + m_off) * D * 2ULL;

                // V -> scratch (with optional unweighted V-RMSNorm)
                st.emit_dma_tensor(make_s2l_2d(tm, D, v_stride, DmaFormat::Bf16,
                                               cfg.tag_act, base_v + v_in_off, qk_bf_addr));
                if (cfg.has_v_norm) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                    emit_lmem_rmsnorm_fp32(st, tm, D, cfg.v_norm_eps, qk_f32_addr, 0u, m_blk_addr, false);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_f32_addr);
                }
                st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                               qk_bf_addr, cfg.tag_act, cfg.offset_v_scratch + kv_dst_off));

                // K -> optional K-Norm -> optional RoPE -> scratch
                st.emit_dma_tensor(make_s2l_2d(tm, D, k_stride, DmaFormat::Bf16,
                                               cfg.tag_act, base_k + k_in_off, qk_bf_addr));
                if (has_qk_norm || cfg.apply_rope) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                    if (has_qk_norm) {
                        emit_qk_norm_lmem(st, tm, knw_bc, knb_bc);
                    }
                    if (cfg.apply_rope) {
                        const uint64_t cs_off = static_cast<uint64_t>(m_off) * half_R * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                                       cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos_addr));
                        st.emit_dma_tensor(make_s2l_2d(tm, half_R, half_R, DmaFormat::Fp32,
                                                       cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin_addr));
                        if (cfg.rope_interleaved) {
                            emit_lmem_norm_rope_fp32(st, tm, D, R, qk_f32_addr, qk_rot_addr,
                                                     cos_addr, sin_addr, rope_t0, rope_t1);
                        } else {
                            emit_lmem_neox_rope_fp32(st, tm, D, R, qk_f32_addr, qk_rot_addr,
                                                     cos_addr, sin_addr, rope_t0, rope_t1);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_rot_addr);
                    } else {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_f32_addr);
                    }
                }
                st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                               qk_bf_addr, cfg.tag_act, cfg.offset_k_scratch + kv_dst_off));
            }
            if (kv_prefix > 0u && cfg.write_kv_state_out) {
                for (uint32_t p_off = 0; p_off < kv_prefix; p_off += B_q) {
                    const uint32_t tp = std::min(B_q, kv_prefix - p_off);
                    const uint64_t src_off = head_kv_off + static_cast<uint64_t>(S + p_off) * D * 2ULL;
                    const uint64_t st_out_off = (static_cast<uint64_t>(p_off) * kv_dim + kh * D) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tp, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_k_scratch + src_off, qk_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(tp, D, kv_dim, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_kv_state, cfg.offset_k_state_out + st_out_off));
                    st.emit_dma_tensor(make_s2l_2d(tp, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_v_scratch + src_off, qk_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(tp, D, kv_dim, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_kv_state, cfg.offset_v_state_out + st_out_off));
                }
            }
            if (has_tail_pad) {
                const uint32_t tail_rows = kv_bucket - S_kv;
                const uint32_t zero_w_f32 = D / 2u;
                for (uint32_t r_off = 0; r_off < tail_rows; r_off += B_q) {
                    const uint32_t zr = std::min(B_q, tail_rows - r_off);
                    const uint64_t dst_off = head_kv_off + static_cast<uint64_t>(S_kv + r_off) * D * 2ULL;
                    emit_ar_zero_f32(st, zr, zero_w_f32, qk_bf_addr);
                    st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_act, cfg.offset_k_scratch + dst_off));
                    st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_act, cfg.offset_v_scratch + dst_off));
                }
            }
        }
    }

    if (!local_kv_ownership && num_cores > 1u) {
        cmd_buf.emit_all_cores_barrier(cfg.kv_ready_msg_id);
    }

    // Phase B: Q prep + Double-Buffered Bidirectional 2D-Masked Online FlashAttention
    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        for (uint32_t qh : core_q_heads[c]) {
            const uint32_t kh = qh / gqa_ratio;
            const uint64_t head_kv_off = static_cast<uint64_t>(kh) * kv_head_stride_bytes;

            for (uint32_t q_off = 0; q_off < S; q_off += B_q) {
                const uint32_t cur_bq = std::min(B_q, S - q_off);
                const uint64_t q_in_off = (static_cast<uint64_t>(q_off) * qkv_stride + qh * D) * 2ULL;
                const uint64_t out_off = (static_cast<uint64_t>(q_off) * q_dim + qh * D) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(cur_bq, D, qkv_stride, DmaFormat::Bf16,
                                               cfg.tag_act, base_q + q_in_off, qk_bf_addr));
                if (has_qk_norm || cfg.apply_rope) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, qk_f32_addr, qk_bf_addr);
                    if (has_qk_norm) {
                        emit_qk_norm_lmem(st, cur_bq, qnw_bc, qnb_bc);
                    }
                    if (cfg.apply_rope) {
                        const uint64_t cs_off = static_cast<uint64_t>(q_off) * half_R * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(cur_bq, half_R, half_R, DmaFormat::Fp32,
                                                       cfg.tag_rope_mask, cfg.offset_rope_cos + cs_off, cos_addr));
                        st.emit_dma_tensor(make_s2l_2d(cur_bq, half_R, half_R, DmaFormat::Fp32,
                                                       cfg.tag_rope_mask, cfg.offset_rope_sin + cs_off, sin_addr));
                        if (cfg.rope_interleaved) {
                            emit_lmem_norm_rope_fp32(st, cur_bq, D, R, qk_f32_addr, qk_rot_addr,
                                                     cos_addr, sin_addr, rope_t0, rope_t1);
                        } else {
                            emit_lmem_neox_rope_fp32(st, cur_bq, D, R, qk_f32_addr, qk_rot_addr,
                                                     cos_addr, sin_addr, rope_t0, rope_t1);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qk_bf_addr, qk_rot_addr);
                    } else {
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qk_bf_addr, qk_f32_addr);
                    }
                }

                auto load_kv_blk = [&](uint32_t blk) {
                    const uint32_t slot = blk & 1u;
                    const uint64_t kv_blk_off = head_kv_off + static_cast<uint64_t>(blk * B_kv) * D * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_k_scratch + kv_blk_off, k_blk_bf[slot]));
                    st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_v_scratch + kv_blk_off, v_blk_bf[slot]));
                };

                load_kv_blk(0);

                for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
                    const uint32_t slot = blk & 1u;
                    const uint64_t mask_off = cfg.offset_attn_mask +
                                              static_cast<uint64_t>(qh) * cfg.attn_mask_head_stride +
                                              (static_cast<uint64_t>(q_off) * kv_bucket + blk * B_kv) * 4ULL;
                    // Load 2D mask tile [cur_bq, B_kv] F32 before adding to scores
                    st.emit_dma_tensor(make_s2l_2d(cur_bq, B_kv, kv_bucket, DmaFormat::Fp32,
                                                   cfg.tag_rope_mask, mask_off, mask_f32_addr));

                    st.parallel_begin();
                    if (blk + 1u < num_kv_blocks) {
                        load_kv_blk(blk + 1u);
                    }

                    st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, B_kv, B_kv, D,
                                         qk_bf_addr, k_blk_bf[slot], s_f32_addr, TiuPrec::Fp32));
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, B_kv,
                                  s_f32_addr, s_f32_addr, f32_bits(attn_scale));
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                s_f32_addr, s_f32_addr, mask_f32_addr);

                    const uint32_t prev_max = (blk & 1u) ? m_new_addr : m_prev_addr;
                    const uint32_t next_max = (blk & 1u) ? m_prev_addr : m_new_addr;
                    const uint32_t block_max = (blk > 0u) ? m_blk_addr : next_max;
                    emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, B_kv, block_max, s_f32_addr);

                    if (blk == 0u) {
                        emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                        s_f32_addr, s_f32_addr, block_max);
                        emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, p_f32_addr,
                                           exp_t0_addr, exp_t1_addr, exp_t2_addr);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv,
                                      l_prev_addr, p_f32_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, p_f32_addr);
                        st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                             s_bf_addr, v_blk_bf[slot], o_acc_addr, TiuPrec::Fp32));
                    } else {
                        emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1, next_max, prev_max, m_blk_addr);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1, alpha_addr, prev_max, next_max);
                        emit_lmem_fp32_exp(st, cur_bq, 1, alpha_addr, alpha_addr,
                                           col_t0_addr, col_t1_addr, col_t2_addr);
                        emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, B_kv,
                                        s_f32_addr, s_f32_addr, next_max);
                        emit_lmem_fp32_exp(st, cur_bq, B_kv, s_f32_addr, p_f32_addr,
                                           exp_t0_addr, exp_t1_addr, exp_t2_addr);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bq, B_kv,
                                      l_blk_addr, p_f32_addr);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, 1,
                                    l_prev_addr, l_prev_addr, alpha_addr);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, 1,
                                    l_prev_addr, l_prev_addr, l_blk_addr);
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                        o_acc_addr, o_acc_addr, alpha_addr);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, B_kv, s_bf_addr, p_f32_addr);
                        st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bq, D, B_kv, D,
                                             s_bf_addr, v_blk_bf[slot], pv_f32_addr, TiuPrec::Fp32));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D,
                                    o_acc_addr, o_acc_addr, pv_f32_addr);
                    }
                    st.parallel_end();
                }

                emit_rcp_pos_fp32(st, cur_bq, 1, alpha_addr, l_prev_addr);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                o_acc_addr, o_acc_addr, alpha_addr);
                if (cfg.has_attn_gate) {
                    const uint32_t g_stride = (cfg.attn_gate_stride > 0u) ? cfg.attn_gate_stride : H_q;
                    const uint64_t g_off = cfg.offset_attn_gate +
                                           (static_cast<uint64_t>(q_off) * g_stride + qh) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(cur_bq, 1u, g_stride, DmaFormat::Bf16,
                                                   cfg.tag_act, g_off, m_blk_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, 1u, m_new_addr, m_blk_addr);
                    emit_lmem_fp32_sigmoid(st, cur_bq, 1u, m_new_addr, alpha_addr,
                                           l_blk_addr, col_t0_addr, col_t1_addr, col_t2_addr);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                    o_acc_addr, o_acc_addr, alpha_addr);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, pv_bf_addr, o_acc_addr);
                st.emit_dma_tensor(make_l2s_2d(cur_bq, D, q_dim, DmaFormat::Bf16,
                                               pv_bf_addr, cfg.tag_act, cfg.offset_out + out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 2. 1/2/4-Core Elementwise Unary Activation, Split-GLU, and L2 Normalize
// ============================================================================

uint32_t emit_unary_act_4core(MultiCoreCmdBuffer& cmd_buf, const UnaryActConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0) {
        throw std::invalid_argument("UnaryActConfig: M and N must be > 0");
    }
    const uint32_t num_cores = cmd_buf.num_cores();

    // Shard across N if N is divisible by num_cores * 16, else shard across M
    const bool shard_n = ((cfg.N % (num_cores * 16u)) == 0);
    uint32_t c_start[kCoreNum] = {0}, c_len[kCoreNum] = {0};
    if (shard_n) {
        partition_n_cores(cfg.N, num_cores, c_start, c_len);
    } else {
        partition_rows_cores(cfg.M, num_cores, c_start, c_len);
    }

    const uint32_t max_w = shard_n ? *std::max_element(c_len, c_len + num_cores) : cfg.N;
    const uint32_t max_m = shard_n ? cfg.M : *std::max_element(c_len, c_len + num_cores);

    // Tile across rows (tm) and cols (tw) so 8 FP32/BF16 buffers fit comfortably in 256 KiB/lane
    uint32_t tw_cap = std::min<uint32_t>(max_w, 256u);
    uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 64u);
    auto calc_lmem = [&](uint32_t tm, uint32_t tw) {
        return align64(lmem_tensor_bytes(tm, tw, TiuPrec::Bf16)) +
               7u * align64(lmem_tensor_bytes(tm, tw, TiuPrec::Fp32));
    };
    while (calc_lmem(tm_cap, tw_cap) > kLaneSize && tm_cap > 16u) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (calc_lmem(tm_cap, tw_cap) > kLaneSize && tw_cap > 16u) {
        tw_cap = std::max<uint32_t>(16u, tw_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_addr = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Bf16));
    const uint32_t x_f = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t y_f = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t0 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t1 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t2 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t3 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t4 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("UnaryAct LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (c_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t m0 = shard_n ? 0u : c_start[c];
        const uint32_t m_tot = shard_n ? cfg.M : c_len[c];
        const uint32_t n0 = shard_n ? c_start[c] : 0u;
        const uint32_t n_tot = shard_n ? c_len[c] : cfg.N;

        for (uint32_t lm = 0; lm < m_tot; lm += tm_cap) {
            const uint32_t tm = std::min(tm_cap, m_tot - lm);
            for (uint32_t ln = 0; ln < n_tot; ln += tw_cap) {
                const uint32_t tw = std::min(tw_cap, n_tot - ln);
                const uint64_t elem_off = (static_cast<uint64_t>(m0 + lm) * cfg.N + (n0 + ln)) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(tm, tw, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_input, cfg.offset_input + elem_off, bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, x_f, bf_addr);
                switch (cfg.kind) {
                    case UnaryActKind::GeluTanh:
                        emit_lmem_fp32_gelu_tanh(st, tm, tw, x_f, y_f, t0, t1, t2, t3);
                        break;
                    case UnaryActKind::GeluErf:
                        emit_lmem_fp32_gelu_erf(st, tm, tw, x_f, y_f, t0, t1, t2, t3, t4);
                        break;
                    case UnaryActKind::Silu:
                        emit_lmem_fp32_sigmoid(st, tm, tw, x_f, y_f, t0, t1, t2, t3);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tw, y_f, x_f, y_f);
                        break;
                    case UnaryActKind::Relu:
                        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tw, y_f, x_f, f32_bits(0.0f));
                        break;
                    case UnaryActKind::Tanh:
                        emit_lmem_fp32_tanh(st, tm, tw, x_f, y_f, t0, t1, t2, t3);
                        break;
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, bf_addr, y_f);
                st.emit_dma_tensor(make_l2s_2d(tm, tw, cfg.N, DmaFormat::Bf16,
                                               bf_addr, cfg.tag_output, cfg.offset_output + elem_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_split_glu_4core(MultiCoreCmdBuffer& cmd_buf, const SplitGluConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.ffn_size == 0 || (cfg.ffn_size % (num_cores * 16u)) != 0) {
        throw std::invalid_argument("SplitGluConfig: M > 0 and ffn_size must be multiple of num_cores*16");
    }

    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_n_cores(cfg.ffn_size, num_cores, n_start, n_len);
    const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);

    uint32_t tw_cap = std::min<uint32_t>(max_n, 256u);
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
    auto calc_lmem = [&](uint32_t tm, uint32_t tw) {
        return align64(lmem_tensor_bytes(tm, tw, TiuPrec::Bf16)) +
               8u * align64(lmem_tensor_bytes(tm, tw, TiuPrec::Fp32));
    };
    while (calc_lmem(tm_cap, tw_cap) > kLaneSize && tm_cap > 16u) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (calc_lmem(tm_cap, tw_cap) > kLaneSize && tw_cap > 16u) {
        tw_cap = std::max<uint32_t>(16u, tw_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_addr = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Bf16));
    const uint32_t gate_f = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t up_f = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t out_f = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t0 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t1 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t2 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t3 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t t4 = alloc(lmem_tensor_bytes(tm_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("SplitGlu LMEM exceeds 256 KiB/lane");
    }

    const uint32_t in_stride = 2u * cfg.ffn_size;
    const uint32_t gate_col_base = cfg.swapped ? cfg.ffn_size : 0u;
    const uint32_t up_col_base = cfg.swapped ? 0u : cfg.ffn_size;

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (n_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t lm = 0; lm < cfg.M; lm += tm_cap) {
            const uint32_t tm = std::min(tm_cap, cfg.M - lm);
            for (uint32_t ln = 0; ln < n_len[c]; ln += tw_cap) {
                const uint32_t tw = std::min(tw_cap, n_len[c] - ln);
                const uint32_t col = n_start[c] + ln;
                const uint64_t g_off = (static_cast<uint64_t>(lm) * in_stride + gate_col_base + col) * 2ULL;
                const uint64_t u_off = (static_cast<uint64_t>(lm) * in_stride + up_col_base + col) * 2ULL;
                const uint64_t o_off = (static_cast<uint64_t>(lm) * cfg.ffn_size + col) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(tm, tw, in_stride, DmaFormat::Bf16,
                                               cfg.tag_input, cfg.offset_input + g_off, bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, gate_f, bf_addr);
                st.emit_dma_tensor(make_s2l_2d(tm, tw, in_stride, DmaFormat::Bf16,
                                               cfg.tag_input, cfg.offset_input + u_off, bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tw, up_f, bf_addr);

                emit_lmem_glu_act_fp32(st, cfg.act, tm, tw, gate_f, up_f, out_f, t0, t1, t2, t3, t4);

                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tw, bf_addr, out_f);
                st.emit_dma_tensor(make_l2s_2d(tm, tw, cfg.ffn_size, DmaFormat::Bf16,
                                               bf_addr, cfg.tag_output, cfg.offset_output + o_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_l2_norm_4core(MultiCoreCmdBuffer& cmd_buf, const L2NormConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % 16u) != 0) {
        throw std::invalid_argument("L2NormConfig: M > 0 and hidden must be multiple of 16");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_rows_cores(cfg.M, num_cores, m_start, m_len);
    const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(1u, max_m), 64u);
    auto calc_lmem = [&](uint32_t tm) {
        return align64(lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Bf16)) +
               align64(lmem_tensor_bytes(tm, cfg.hidden, TiuPrec::Fp32)) +
               align64(lmem_tensor_bytes(tm, 1, TiuPrec::Fp32));
    };
    while (calc_lmem(tm_cap) > kLaneSize && tm_cap > 16u) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_addr = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Bf16));
    const uint32_t x_f = alloc(lmem_tensor_bytes(tm_cap, cfg.hidden, TiuPrec::Fp32));
    const uint32_t red_addr = alloc(lmem_tensor_bytes(tm_cap, 1, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("L2Norm LMEM exceeds 256 KiB/lane");
    }

    const float eps_sq = cfg.eps * cfg.eps;
    for (uint32_t c = 0; c < num_cores; ++c) {
        if (m_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t lm = 0; lm < m_len[c]; lm += tm_cap) {
            const uint32_t tm = std::min(tm_cap, m_len[c] - lm);
            const uint64_t row_off = static_cast<uint64_t>(m_start[c] + lm) * cfg.hidden * 2ULL;

            st.emit_dma_tensor(make_s2l_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           cfg.tag_input, cfg.offset_input + row_off, bf_addr));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cfg.hidden, x_f, bf_addr);
            emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, tm, cfg.hidden, red_addr, x_f);
            emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, 1, red_addr, red_addr, f32_bits(eps_sq));
            emit_rsqrt_fp32(st, tm, 1, red_addr, red_addr);
            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, cfg.hidden, x_f, x_f, red_addr);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, cfg.hidden, bf_addr, x_f);
            st.emit_dma_tensor(make_l2s_2d(tm, cfg.hidden, cfg.hidden, DmaFormat::Bf16,
                                           bf_addr, cfg.tag_output, cfg.offset_output + row_off));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 3. 1/2/4-Core Gated Causal Short Convolution (shortconv)
// ============================================================================

uint32_t emit_gated_shortconv_4core(MultiCoreCmdBuffer& cmd_buf, const GatedShortConvConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden;
    const uint32_t K = cfg.conv_kernel;
    if (H == 0 || (H % (num_cores * kNpuNum)) != 0 || K < 2u || K > 8u ||
        cfg.n_seqs == 0 || cfg.n_seq_tokens == 0) {
        throw std::invalid_argument("GatedShortConvConfig: invalid dimensions");
    }

    const uint32_t d_conv = K - 1u;
    const uint32_t H_core = H / num_cores;
    const uint32_t w_lane = H_core / kNpuNum;
    const uint32_t w_eu_f32 = align_up(w_lane, prec_eu_elems(TiuPrec::Fp32));
    const uint32_t row_f32_bytes = w_eu_f32 * 4u;
    const uint32_t row_bf16_bytes = align_up(w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;

    // Choose token chunk T_blk so all LMEM buffers fit inside 256 KiB/lane
    uint32_t t_blk = std::min<uint32_t>(cfg.n_seq_tokens, 64u);
    auto calc_lmem = [&](uint32_t tb) -> uint32_t {
        uint32_t sz = 0;
        sz += align64(K * row_f32_bytes);              // conv_w [K, 16, w_lane] F32
        sz += align64((d_conv + tb) * row_f32_bytes);  // bx_win [d_conv + tb, 16, w_lane] F32
        sz += align64(tb * row_bf16_bytes);            // bf_tmp0 [tb, 16, w_lane] BF16
        sz += align64(tb * row_bf16_bytes);            // bf_tmp1 [tb, 16, w_lane] BF16
        sz += align64(tb * row_f32_bytes);             // f_tmp0  [tb, 16, w_lane] F32
        sz += align64(tb * row_f32_bytes);             // f_tmp1  [tb, 16, w_lane] F32
        sz += align64(tb * row_f32_bytes);             // acc     [tb, 16, w_lane] F32
        return sz;
    };
    while (calc_lmem(t_blk) > kLaneSize && t_blk > 1u) {
        t_blk = std::max<uint32_t>(1u, t_blk / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t w_lmem = alloc(K * row_f32_bytes);
    const uint32_t bx_win = alloc((d_conv + t_blk) * row_f32_bytes);
    const uint32_t bf_tmp0 = alloc(t_blk * row_bf16_bytes);
    const uint32_t bf_tmp1 = alloc(t_blk * row_bf16_bytes);
    const uint32_t f_tmp0 = alloc(t_blk * row_f32_bytes);
    const uint32_t f_tmp1 = alloc(t_blk * row_f32_bytes);
    const uint32_t acc_lmem = alloc(t_blk * row_f32_bytes);
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("GatedShortConv LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    const uint32_t bcx_stride = 3u * H;

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        const uint32_t ch_base = c * H_core;

        // Load time-major conv_w [K, 16, w_lane] F32 once per core
        st.emit_dma_tensor(
            make_s2l_3d_16lane_strided(K, w_lane, H, DmaFormat::Fp32,
                                       cfg.tag_weights,
                                       cfg.offset_conv_w + static_cast<uint64_t>(ch_base) * 4ULL,
                                       w_lmem),
            cfg.conv_w_role, PatchRole::None, cfg.slot_conv_w);

        for (uint32_t s = 0; s < cfg.n_seqs; ++s) {
            const uint64_t state_off =
                cfg.offset_conv_state + static_cast<uint64_t>(s) * cfg.conv_state_slot_stride +
                static_cast<uint64_t>(ch_base) * 4ULL;

            // Load initial d_conv history rows into bx_win[0 .. d_conv-1]
            if (cfg.has_state) {
                st.emit_dma_tensor(
                    make_s2l_3d_16lane_strided(d_conv, w_lane, H, DmaFormat::Fp32,
                                               cfg.tag_conv_state, state_off, bx_win),
                    cfg.conv_state_role, PatchRole::None, cfg.slot_conv_state);
            } else {
                emit_ar_zero_f32(st, kNpuNum, w_lane, bx_win, d_conv);
            }

            const uint32_t seq_tok_base = s * cfg.n_seq_tokens;

            for (uint32_t t0 = 0; t0 < cfg.n_seq_tokens; t0 += t_blk) {
                const uint32_t tb = std::min(t_blk, cfg.n_seq_tokens - t0);
                const uint32_t m_abs = seq_tok_base + t0;
                const uint64_t b_off = cfg.offset_bcx + (static_cast<uint64_t>(m_abs) * bcx_stride + ch_base) * 2ULL;
                const uint64_t c_off = b_off + static_cast<uint64_t>(H) * 2ULL;
                const uint64_t x_off = b_off + static_cast<uint64_t>(2u * H) * 2ULL;
                const uint64_t y_off = cfg.offset_out + (static_cast<uint64_t>(m_abs) * H + ch_base) * 2ULL;

                // Load b and x [tb, 16, w_lane] BF16 -> FP32 -> bx_win[d_conv .. d_conv + tb - 1] = b * x
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, bcx_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, b_off, bf_tmp0));
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, bcx_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, x_off, bf_tmp1));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_tmp0, bf_tmp0, tb);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_tmp1, bf_tmp1, tb);
                const uint32_t bx_cur_addr = bx_win + d_conv * row_f32_bytes;
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, bx_cur_addr, f_tmp0, f_tmp1, tb);

                // Overlap loading c [tb, 16, w_lane] BF16 while computing depthwise causal conv!
                st.parallel_begin();
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, bcx_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, c_off, bf_tmp0));
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t src_win = bx_win + k * row_f32_bytes;
                    const uint32_t tap_w = w_lmem + k * row_f32_bytes;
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
                    mul.res0_addr = (k == 0u) ? acc_lmem : f_tmp0;
                    mul.opd0_addr = src_win;
                    mul.opd1_addr = tap_w;
                    st.emit_ar(mul);
                    if (k > 0u) {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane,
                                    acc_lmem, acc_lmem, f_tmp0, tb);
                    }
                }
                st.parallel_end();

                // y = bf16(c * acc)
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_tmp0, bf_tmp0, tb);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, acc_lmem, acc_lmem, f_tmp0, tb);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf_tmp1, acc_lmem, tb);

                // Overlap storing y while shifting last d_conv rows of bx_win to bx_win[0..d_conv-1]
                const bool more_blocks = (t0 + tb < cfg.n_seq_tokens);
                const uint32_t tail_src = bx_win + tb * row_f32_bytes;
                st.parallel_begin();
                st.emit_dma_tensor(make_l2s_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              bf_tmp1, cfg.tag_act, y_off));
                if (more_blocks || cfg.has_state) {
                    // Copy sequentially in ascending index order (safe when tail_src > bx_win!)
                    for (uint32_t j = 0; j < d_conv; ++j) {
                        emit_ar_copy(st, TiuPrec::Fp32, kNpuNum, w_lane,
                                     bx_win + j * row_f32_bytes,
                                     tail_src + j * row_f32_bytes, 1u);
                    }
                }
                st.parallel_end();
            }

            // Commit updated d_conv history rows back to persistent conv_state(s)
            if (cfg.has_state) {
                st.emit_dma_tensor(
                    make_l2s_3d_16lane_strided(d_conv, w_lane, H, DmaFormat::Fp32,
                                               bx_win, cfg.tag_conv_state, state_off),
                    PatchRole::None, cfg.conv_state_role, cfg.slot_conv_state);
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 3b. 1/2/4-Core Gated Depthwise Spatial 2D Convolution & 2x2 Spatial Interleave
// ============================================================================

uint32_t emit_gated_conv2d_dw_4core(MultiCoreCmdBuffer& cmd_buf, const GatedConv2dDwConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden;
    const uint32_t gh = cfg.grid_h;
    const uint32_t gw = cfg.grid_w;
    if (H == 0 || (H % (num_cores * kNpuNum)) != 0 || gh == 0 || gw == 0) {
        throw std::invalid_argument("GatedConv2dDwConfig: invalid dimensions");
    }
    if (cfg.has_spatial_conv &&
        (cfg.kh == 0 || cfg.kw == 0 || (cfg.kh & 1u) == 0 || (cfg.kw & 1u) == 0 ||
         cfg.kh > 5u || cfg.kw > 5u)) {
        throw std::invalid_argument("GatedConv2dDwConfig: kernel must be odd in [1..5]");
    }

    const uint32_t H_core = H / num_cores;
    const uint32_t w_lane = H_core / kNpuNum;
    const uint32_t w_eu_f32 = align_up(w_lane, prec_eu_elems(TiuPrec::Fp32));
    const uint32_t row_f32_bytes = w_eu_f32 * 4u;
    const uint32_t row_bf16_bytes = align_up(w_lane, prec_eu_elems(TiuPrec::Bf16)) * 2u;
    const uint32_t proj_stride = 3u * H;

    if (!cfg.has_spatial_conv) {
        const uint32_t S = gh * gw;
        uint32_t t_blk = std::min<uint32_t>(S, 64u);
        auto calc_pw = [&](uint32_t tb) -> uint32_t {
            return align64(tb * row_bf16_bytes) * 2u + align64(tb * row_f32_bytes) * 3u;
        };
        while (calc_pw(t_blk) > kLaneSize && t_blk > 1u) {
            t_blk = std::max<uint32_t>(1u, t_blk / 2u);
        }
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t bf0 = alloc(t_blk * row_bf16_bytes);
        const uint32_t bf1 = alloc(t_blk * row_bf16_bytes);
        const uint32_t f0 = alloc(t_blk * row_f32_bytes);
        const uint32_t f1 = alloc(t_blk * row_f32_bytes);
        const uint32_t acc = alloc(t_blk * row_f32_bytes);
        if (cur > kLaneSize) {
            throw std::runtime_error("GatedConv2dDw pointwise LMEM exceeds 256 KiB/lane");
        }
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            const uint32_t ch_base = c * H_core;
            for (uint32_t t0 = 0; t0 < S; t0 += t_blk) {
                const uint32_t tb = std::min(t_blk, S - t0);
                const uint64_t b_off = cfg.offset_proj + (static_cast<uint64_t>(t0) * proj_stride + ch_base) * 2ULL;
                const uint64_t m_off = b_off + static_cast<uint64_t>(H) * 2ULL;
                const uint64_t x_off = b_off + static_cast<uint64_t>(2u * H) * 2ULL;
                const uint64_t y_off = cfg.offset_out + (static_cast<uint64_t>(t0) * H + ch_base) * 2ULL;
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, proj_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, b_off, bf0));
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, proj_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, x_off, bf1));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f0, bf0, tb);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f1, bf1, tb);
                st.parallel_begin();
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, proj_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, m_off, bf0));
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, acc, f0, f1, tb);
                st.parallel_end();
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f0, bf0, tb);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, acc, acc, f0, tb);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf1, acc, tb);
                st.emit_dma_tensor(make_l2s_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                              bf1, cfg.tag_act, y_off));
            }
        }
        if (cfg.emit_end_barrier) {
            cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
        }
        return cur;
    }

    const uint32_t kh = cfg.kh;
    const uint32_t kw = cfg.kw;
    const uint32_t n_taps = kh * kw;
    const uint32_t pad_y = kh / 2u;
    const uint32_t pad_x = kw / 2u;

    uint32_t x_blk = std::min<uint32_t>(gw, 64u);
    auto calc_lmem = [&](uint32_t xb) -> uint32_t {
        const uint32_t win_w = xb + 2u * pad_x;
        uint32_t sz = 0;
        sz += align64(n_taps * row_f32_bytes);
        sz += kh * align64(win_w * row_f32_bytes);
        sz += align64(win_w * row_bf16_bytes);
        sz += align64(win_w * row_bf16_bytes);
        sz += align64(win_w * row_f32_bytes);
        sz += align64(win_w * row_f32_bytes);
        sz += align64(xb * row_f32_bytes);
        return sz;
    };
    while (calc_lmem(x_blk) > kLaneSize && x_blk > 1u) {
        x_blk = std::max<uint32_t>(1u, x_blk / 2u);
    }

    const uint32_t win_w_cap = x_blk + 2u * pad_x;
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t w_lmem = alloc(n_taps * row_f32_bytes);
    uint32_t win_lmem[5] = {0, 0, 0, 0, 0};
    for (uint32_t r = 0; r < kh; ++r) {
        win_lmem[r] = alloc(win_w_cap * row_f32_bytes);
    }
    const uint32_t bf_tmp0 = alloc(win_w_cap * row_bf16_bytes);
    const uint32_t bf_tmp1 = alloc(win_w_cap * row_bf16_bytes);
    const uint32_t f_tmp0 = alloc(win_w_cap * row_f32_bytes);
    const uint32_t f_tmp1 = alloc(win_w_cap * row_f32_bytes);
    const uint32_t acc_lmem = alloc(x_blk * row_f32_bytes);
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("GatedConv2dDw LMEM exceeds 256 KiB/lane: " + std::to_string(peak_lmem));
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        const uint32_t ch_base = c * H_core;

        st.emit_dma_tensor(
            make_s2l_3d_16lane_strided(n_taps, w_lane, H, DmaFormat::Fp32,
                                       cfg.tag_weights,
                                       cfg.offset_conv_w + static_cast<uint64_t>(ch_base) * 4ULL,
                                       w_lmem));

        for (uint32_t x0 = 0; x0 < gw; x0 += x_blk) {
            const uint32_t xb = std::min(x_blk, gw - x0);
            const uint32_t x_load_start = (x0 >= pad_x) ? (x0 - pad_x) : 0u;
            const uint32_t x_load_end = std::min(gw, x0 + xb + pad_x);
            const uint32_t x_load_len = x_load_end - x_load_start;
            const uint32_t left_zeros = (x0 < pad_x) ? (pad_x - x0) : 0u;
            const uint32_t right_zeros = (x0 + xb + pad_x > gw) ? (x0 + xb + pad_x - gw) : 0u;

            for (uint32_t r = 0; r < kh; ++r) {
                if (left_zeros > 0u) {
                    emit_ar_zero_f32(st, kNpuNum, w_lane, win_lmem[r], left_zeros);
                }
                if (right_zeros > 0u) {
                    emit_ar_zero_f32(st, kNpuNum, w_lane,
                                     win_lmem[r] + (left_zeros + x_load_len) * row_f32_bytes,
                                     right_zeros);
                }
            }

            auto load_gated_row = [&](uint32_t yi) {
                const uint32_t slot = yi % kh;
                const uint32_t tok_start = yi * gw + x_load_start;
                const uint64_t f_off =
                    cfg.offset_proj + (static_cast<uint64_t>(tok_start) * proj_stride + ch_base) * 2ULL;
                const uint64_t t_off = f_off + static_cast<uint64_t>(2u * H) * 2ULL;
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(x_load_len, w_lane, proj_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, f_off, bf_tmp0));
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(x_load_len, w_lane, proj_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, t_off, bf_tmp1));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_tmp0, bf_tmp0, x_load_len);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_tmp1, bf_tmp1, x_load_len);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane,
                            win_lmem[slot] + left_zeros * row_f32_bytes, f_tmp0, f_tmp1, x_load_len);
            };

            for (uint32_t yi = 0; yi < pad_y && yi < gh; ++yi) {
                load_gated_row(yi);
            }

            for (uint32_t y = 0; y < gh; ++y) {
                if (y + pad_y < gh) {
                    load_gated_row(y + pad_y);
                }

                const uint32_t out_tok = y * gw + x0;
                const uint64_t mid_off =
                    cfg.offset_proj + (static_cast<uint64_t>(out_tok) * proj_stride + H + ch_base) * 2ULL;
                const uint64_t out_off =
                    cfg.offset_out + (static_cast<uint64_t>(out_tok) * H + ch_base) * 2ULL;

                st.parallel_begin();
                st.emit_dma_tensor(make_s2l_3d_16lane_strided(xb, w_lane, proj_stride, DmaFormat::Bf16,
                                                              cfg.tag_act, mid_off, bf_tmp0));
                bool first_tap = true;
                for (uint32_t ky = 0; ky < kh; ++ky) {
                    const int32_t yi = static_cast<int32_t>(y) + static_cast<int32_t>(ky) -
                                       static_cast<int32_t>(pad_y);
                    if (yi < 0 || yi >= static_cast<int32_t>(gh)) continue;
                    const uint32_t row_base = win_lmem[static_cast<uint32_t>(yi) % kh];
                    for (uint32_t kx = 0; kx < kw; ++kx) {
                        const uint32_t src_win = row_base + kx * row_f32_bytes;
                        const uint32_t tap_w = w_lmem + (ky * kw + kx) * row_f32_bytes;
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
                        mul.res0_n = static_cast<uint16_t>(xb);
                        mul.res0_c = static_cast<uint16_t>(kNpuNum);
                        mul.res0_w = static_cast<uint16_t>(w_lane);
                        mul.res0_addr = first_tap ? acc_lmem : f_tmp0;
                        mul.opd0_addr = src_win;
                        mul.opd1_addr = tap_w;
                        st.emit_ar(mul);
                        if (!first_tap) {
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane,
                                        acc_lmem, acc_lmem, f_tmp0, xb);
                        }
                        first_tap = false;
                    }
                }
                st.parallel_end();

                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_tmp0, bf_tmp0, xb);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, acc_lmem, acc_lmem, f_tmp0, xb);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf_tmp1, acc_lmem, xb);
                st.emit_dma_tensor(make_l2s_3d_16lane_strided(xb, w_lane, H, DmaFormat::Bf16,
                                                              bf_tmp1, cfg.tag_act, out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

void emit_vit_spatial_interleave_2x2_4core(MultiCoreCmdBuffer& cmd_buf,
                                           const VitSpatialInterleave2x2Config& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.grid_h < 2u || (cfg.grid_h & 1u) != 0 ||
        cfg.grid_w < 2u || (cfg.grid_w & 1u) != 0 ||
        cfg.hidden == 0 || (cfg.hidden % 16u) != 0 ||
        2u * cfg.hidden > 65535u) {
        throw std::invalid_argument("VitSpatialInterleave2x2Config: invalid dimensions");
    }

    const uint32_t by_total = cfg.grid_h / 2u;
    const uint32_t bx_total = cfg.grid_w / 2u;
    const uint32_t H = cfg.hidden;
    const uint32_t pair_elems = 2u * H;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t by_start = (c * by_total) / num_cores;
        const uint32_t by_end = ((c + 1u) * by_total) / num_cores;
        if (by_start >= by_end) continue;
        const uint32_t by_len = by_end - by_start;
        auto& st = cmd_buf.core(c);

        for (uint32_t dy = 0; dy < 2u; ++dy) {
            DmaTensorDesc d;
            d.stride_enable = 1;
            d.src_data_format = DmaFormat::Bf16;
            d.src_nsize = static_cast<uint16_t>(by_len);
            d.src_csize = static_cast<uint16_t>(bx_total);
            d.src_hsize = 1;
            d.src_wsize = static_cast<uint16_t>(pair_elems);
            d.src_nstride = 2u * cfg.grid_w * H;
            d.src_cstride = pair_elems;
            d.src_hstride = pair_elems;
            d.src_wstride = 1;

            d.dst_nsize = static_cast<uint16_t>(by_len);
            d.dst_csize = static_cast<uint16_t>(bx_total);
            d.dst_hsize = 1;
            d.dst_wsize = static_cast<uint16_t>(pair_elems);
            d.dst_nstride = bx_total * 4u * H;
            d.dst_cstride = 4u * H;
            d.dst_hstride = 4u * H;
            d.dst_wstride = 1;

            const uint64_t src_elems = static_cast<uint64_t>(2u * by_start + dy) * cfg.grid_w * H;
            const uint64_t dst_elems = static_cast<uint64_t>(by_start) * bx_total * 4u * H +
                                       static_cast<uint64_t>(dy) * pair_elems;
            d.src_addr = make_tagged_addr(cfg.tag_input, cfg.offset_input + src_elems * 2ULL);
            d.dst_addr = make_tagged_addr(cfg.tag_output, cfg.offset_output + dst_elems * 2ULL);
            st.emit_dma_tensor(d);
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
}

// ============================================================================
// 4. 1/2/4-Core Parallel Dense + Sparse MoE Dual-Branch FFN
// ============================================================================

namespace {

// Self-contained 1-Launch GDMA_gather On-Chip Sparse MoE Decode supporting any GluAct (Silu/GeluTanh/GeluErf)
uint32_t emit_onchip_moe_glu_decode_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const ParallelDenseMoeConfig& cfg,
                                          uint64_t norm_moe_off,
                                          uint16_t& msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t N_exp = cfg.moe_ffn_size;
    const uint32_t K_slots = cfg.top_k;
    const uint32_t gs = cfg.group_size;
    const uint32_t ng_h = H / gs;
    const uint32_t ng_exp = N_exp / gs;

    uint32_t peak_lmem = 0;

    // ---- Phase 1: GDMA_gather Gate + Up + GluAct -> offset_moe_act [top_k, N_exp] BF16 ----
    {
        uint32_t exp_n_start[kCoreNum] = {0}, exp_n_len[kCoreNum] = {0};
        partition_n_cores(N_exp, num_cores, exp_n_start, exp_n_len);
        const uint32_t max_core_n = *std::max_element(exp_n_len, exp_n_len + num_cores);

        const uint32_t max_p0 = std::max(plane0_k_bytes(H, cfg.moe_gate_bits), plane0_k_bytes(H, cfg.moe_up_bits));
        const uint32_t max_p1 = std::max(plane1_k_bytes(H, cfg.moe_gate_bits), plane1_k_bytes(H, cfg.moe_up_bits));
        const uint32_t x_sz = lmem_tensor_bytes(1u, H, TiuPrec::Bf16);
        const uint32_t idx_sz = lmem_tensor_bytes(1u, K_slots * 8u, TiuPrec::Int32);

        auto calc_p1 = [&](uint32_t tn) {
            const uint32_t w_sz = div_up(tn, kNpuNum) * u8_eu_stride(max_p0);
            const uint32_t whi_sz = (max_p1 > 0) ? (div_up(tn, kNpuNum) * u8_eu_stride(max_p1)) : 0u;
            const uint32_t q_sz = div_up(tn, kNpuNum) * align_up(ng_h * 4u, kEuBytes);
            const uint32_t u8q_sz = lmem_tensor_bytes(tn, H, TiuPrec::Int8);
            const uint32_t dq_sz = lmem_tensor_bytes(tn, H, TiuPrec::Bf16);
            const uint32_t act_bf = lmem_tensor_bytes(tn, 1u, TiuPrec::Bf16);
            const uint32_t act_f = lmem_tensor_bytes(tn, 1u, TiuPrec::Fp32);
            return align64(x_sz) + align64(idx_sz) + 2u * align64(w_sz) + 2u * align64(whi_sz) +
                   2u * align64(q_sz) + align64(u8q_sz) + align64(dq_sz) +
                   4u * align64(act_bf) + 8u * align64(act_f);
        };

        uint32_t tn_cap = std::min<uint32_t>(max_core_n, 128u);
        while (tn_cap > kNpuNum && calc_p1(tn_cap) > kLaneSize) {
            tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
        }
        // Align tn_cap to slice_n boundaries
        const uint32_t slice_n = cfg.moe_gate_sliced.slice_n;
        if (slice_n > 0 && tn_cap > slice_n) tn_cap = slice_n;

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t x_addr = alloc(x_sz);
        const uint32_t idx_lmem = alloc(idx_sz);
        const uint32_t w_sz = div_up(tn_cap, kNpuNum) * u8_eu_stride(max_p0);
        const uint32_t whi_sz = (max_p1 > 0) ? (div_up(tn_cap, kNpuNum) * u8_eu_stride(max_p1)) : 0u;
        const uint32_t q_sz = div_up(tn_cap, kNpuNum) * align_up(ng_h * 4u, kEuBytes);
        const uint32_t w_addr[2] = {alloc(w_sz), alloc(w_sz)};
        const uint32_t whi_addr[2] = {max_p1 ? alloc(whi_sz) : 0u, max_p1 ? alloc(whi_sz) : 0u};
        const uint32_t q_addr[2] = {alloc(q_sz), alloc(q_sz)};
        const uint32_t u8q_addr = alloc(lmem_tensor_bytes(tn_cap, H, TiuPrec::Int8));
        const uint32_t dq_addr = alloc(lmem_tensor_bytes(tn_cap, H, TiuPrec::Bf16));
        const uint32_t gate_bf = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16));
        const uint32_t up_bf = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16));
        const uint32_t out_bf = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16));
        const uint32_t gate_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t up_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t out_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t0 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t1 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t2 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t3 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t t4 = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("ParallelDenseMoe Phase 1 LMEM overflow");
        }

        for (uint32_t c = 0; c < num_cores; ++c) {
            if (exp_n_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, norm_moe_off, x_addr));
            st.emit_dma_tensor(make_s2l_2d(1u, K_slots * 8u, K_slots * 8u, DmaFormat::Int32,
                                           cfg.tag_act, cfg.offset_top_idx_eu, idx_lmem));

            for (uint32_t s = 0; s < K_slots; ++s) {
                const uint32_t cur_idx = idx_lmem + s * kEuBytes;
                const uint64_t dst_row = cfg.offset_moe_act + static_cast<uint64_t>(s) * N_exp * 2ULL;

                uint32_t ln = 0;
                while (ln < exp_n_len[c]) {
                    const uint32_t n_abs = exp_n_start[c] + ln;
                    const uint32_t s_id = n_abs / slice_n;
                    const uint32_t ln_in = n_abs % slice_n;
                    const uint32_t tn = std::min({tn_cap, exp_n_len[c] - ln, slice_n - ln_in});

                    auto load_mat = [&](const MoeSlicedWeightLayout& sl, uint32_t bits, uint16_t sym_zp, uint32_t buf) {
                        const uint32_t p0 = plane0_k_bytes(H, bits);
                        const uint32_t p1 = plane1_k_bytes(H, bits);
                        const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
                        st.emit_dma_gather(make_s2l_gather_weight(
                            tn, p0, sl.w0_exp_stride, sl.n_experts,
                            cfg.tag_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                            ln_in, cur_idx, w_addr[buf], lm_sn));
                        if (p1 > 0) {
                            st.emit_dma_gather(make_s2l_gather_weight(
                                tn, p1, sl.w1_exp_stride, sl.n_experts,
                                cfg.tag_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                                ln_in, cur_idx, whi_addr[buf], lm_sn));
                        }
                        st.emit_dma_gather(make_s2l_gather_scale(
                            tn, ng_h, sl.q_exp_stride, sl.n_experts, sym_zp,
                            cfg.tag_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                            ln_in, cur_idx, q_addr[buf], lm_sn));
                    };

                    load_mat(cfg.moe_gate_sliced, cfg.moe_gate_bits, cfg.moe_gate_sym_zp, 0);
                    st.parallel_begin();
                    load_mat(cfg.moe_up_sliced, cfg.moe_up_bits, cfg.moe_up_sym_zp, 1);
                    emit_dequant_weight_tile_lmem(st, tn, H, gs, cfg.moe_gate_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_addr,
                                                  cfg.moe_gate_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, tn, 1u, 1u, H, dq_addr, x_addr, gate_bf, TiuPrec::Bf16));
                    st.parallel_end();

                    emit_dequant_weight_tile_lmem(st, tn, H, gs, cfg.moe_up_bits, false,
                                                  w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_addr,
                                                  cfg.moe_up_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, tn, 1u, 1u, H, dq_addr, x_addr, up_bf, TiuPrec::Bf16));

                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tn, 1u, gate_f, gate_bf);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tn, 1u, up_f, up_bf);
                    emit_lmem_glu_act_fp32(st, cfg.moe_glu_act, tn, 1u, gate_f, up_f, out_f, t0, t1, t2, t3, t4);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tn, 1u, out_bf, out_f);

                    // Transpose [tn, 1] -> [1, tn] via CwBc/DMA row-store: store tn rows of 1 BF16 with stride 1
                    DmaTensorDesc store_d;
                    store_d.stride_enable = 1;
                    store_d.src_data_format = DmaFormat::Bf16;
                    store_d.src_nsize = 1;
                    store_d.src_csize = static_cast<uint16_t>(tn);
                    store_d.src_hsize = 1;
                    store_d.src_wsize = 1;
                    store_d.src_nstride = div_up(tn, kNpuNum) * 16u;
                    store_d.src_cstride = 16u;
                    store_d.src_hstride = 16u;
                    store_d.src_wstride = 1;
                    store_d.dst_nsize = 1;
                    store_d.dst_csize = static_cast<uint16_t>(tn);
                    store_d.dst_hsize = 1;
                    store_d.dst_wsize = 1;
                    store_d.dst_nstride = tn;
                    store_d.dst_cstride = 1;
                    store_d.dst_hstride = 1;
                    store_d.dst_wstride = 1;
                    store_d.src_addr = make_lmem_dma_addr(out_bf);
                    store_d.dst_addr = make_tagged_addr(cfg.tag_act, dst_row + static_cast<uint64_t>(n_abs) * 2ULL);
                    st.emit_dma_tensor(store_d);

                    ln += tn;
                }
            }
        }
    }

    cmd_buf.emit_all_cores_barrier(msg++);

    // ---- Phase 2: GDMA_gather DownProj + FP32 Weighted Sum -> offset_moe_out [1, H] BF16 ----
    {
        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_n_cores(H, num_cores, h_start, h_len);
        const uint32_t max_core_h = *std::max_element(h_len, h_len + num_cores);

        const uint32_t p0 = plane0_k_bytes(N_exp, cfg.moe_down_bits);
        const uint32_t p1 = plane1_k_bytes(N_exp, cfg.moe_down_bits);
        const uint32_t act_sz = lmem_tensor_bytes(1u, N_exp, TiuPrec::Bf16);
        const uint32_t idx_sz = lmem_tensor_bytes(1u, K_slots * 8u, TiuPrec::Int32);
        const uint32_t wt_sz = lmem_tensor_bytes(1u, K_slots * 8u, TiuPrec::Fp32);

        const uint32_t slice_n = cfg.moe_down_sliced.slice_n;
        uint32_t tn_cap = std::min<uint32_t>({max_core_h, slice_n, 128u});
        auto calc_p2 = [&](uint32_t tn) {
            const uint32_t w_sz = div_up(tn, kNpuNum) * u8_eu_stride(p0);
            const uint32_t whi_sz = (p1 > 0) ? (div_up(tn, kNpuNum) * u8_eu_stride(p1)) : 0u;
            const uint32_t q_sz = div_up(tn, kNpuNum) * align_up(ng_exp * 4u, kEuBytes);
            const uint32_t u8q_sz = lmem_tensor_bytes(tn, N_exp, TiuPrec::Int8);
            const uint32_t dq_sz = lmem_tensor_bytes(tn, N_exp, TiuPrec::Bf16);
            return align64(act_sz) + align64(idx_sz) + align64(wt_sz) +
                   align64(w_sz) + align64(whi_sz) + align64(q_sz) + align64(u8q_sz) + align64(dq_sz) +
                   align64(lmem_tensor_bytes(tn, 1u, TiuPrec::Bf16)) +
                   3u * align64(lmem_tensor_bytes(tn, 1u, TiuPrec::Fp32)) +
                   align64(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        };
        while (tn_cap > kNpuNum && calc_p2(tn_cap) > kLaneSize) {
            tn_cap = std::max<uint32_t>(kNpuNum, (tn_cap / 2u / kNpuNum) * kNpuNum);
        }

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t act_lmem = alloc(act_sz);
        const uint32_t idx_lmem = alloc(idx_sz);
        const uint32_t wt_lmem = alloc(wt_sz);
        const uint32_t w_addr = alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p0));
        const uint32_t whi_addr = p1 ? alloc(div_up(tn_cap, kNpuNum) * u8_eu_stride(p1)) : 0u;
        const uint32_t q_addr = alloc(div_up(tn_cap, kNpuNum) * align_up(ng_exp * 4u, kEuBytes));
        const uint32_t u8q_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Int8));
        const uint32_t dq_addr = alloc(lmem_tensor_bytes(tn_cap, N_exp, TiuPrec::Bf16));
        const uint32_t out_bf = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Bf16));
        const uint32_t part_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t acc_f = alloc(lmem_tensor_bytes(tn_cap, 1u, TiuPrec::Fp32));
        const uint32_t ws_bc = alloc(lmem_tensor_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);
        if (cur > kLaneSize) {
            throw std::runtime_error("ParallelDenseMoe Phase 2 LMEM overflow");
        }

        const auto& sl = cfg.moe_down_sliced;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (h_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            st.emit_dma_tensor(make_s2l_2d(1u, K_slots * 8u, K_slots * 8u, DmaFormat::Int32,
                                           cfg.tag_act, cfg.offset_top_idx_eu, idx_lmem));
            st.emit_dma_tensor(make_s2l_2d(1u, K_slots * 8u, K_slots * 8u, DmaFormat::Fp32,
                                           cfg.tag_act, cfg.offset_top_w_eu, wt_lmem));

            uint32_t lh = 0;
            while (lh < h_len[c]) {
                const uint32_t h_abs = h_start[c] + lh;
                const uint32_t s_id = h_abs / slice_n;
                const uint32_t ln_in = h_abs % slice_n;
                const uint32_t tn = std::min({tn_cap, h_len[c] - lh, slice_n - ln_in});

                for (uint32_t s = 0; s < K_slots; ++s) {
                    const uint32_t cur_idx = idx_lmem + s * kEuBytes;
                    const uint32_t cur_wt = wt_lmem + s * kEuBytes;
                    const uint64_t act_off = cfg.offset_moe_act + static_cast<uint64_t>(s) * N_exp * 2ULL;

                    st.emit_dma_tensor(make_s2l_2d(1u, N_exp, N_exp, DmaFormat::Bf16,
                                                   cfg.tag_act, act_off, act_lmem));
                    const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
                    st.emit_dma_gather(make_s2l_gather_weight(
                        tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr, lm_sn));
                    if (p1 > 0) {
                        st.emit_dma_gather(make_s2l_gather_weight(
                            tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr, lm_sn));
                    }
                    st.emit_dma_gather(make_s2l_gather_scale(
                        tn, ng_exp, sl.q_exp_stride, sl.n_experts, cfg.moe_down_sym_zp,
                        cfg.tag_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr, lm_sn));

                    emit_dequant_weight_tile_lmem(st, tn, N_exp, gs, cfg.moe_down_bits, false,
                                                  w_addr, whi_addr, u8q_addr, q_addr, dq_addr,
                                                  cfg.moe_down_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, tn, 1u, 1u, N_exp, dq_addr, act_lmem, part_f, TiuPrec::Fp32));
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, ws_bc, cur_wt);
                    if (s == 0u) {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tn, 1u, acc_f, part_f, ws_bc);
                    } else {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tn, 1u, part_f, part_f, ws_bc);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tn, 1u, acc_f, acc_f, part_f);
                    }
                }

                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tn, 1u, out_bf, acc_f);
                DmaTensorDesc store_d;
                store_d.stride_enable = 1;
                store_d.src_data_format = DmaFormat::Bf16;
                store_d.src_nsize = 1;
                store_d.src_csize = static_cast<uint16_t>(tn);
                store_d.src_hsize = 1;
                store_d.src_wsize = 1;
                store_d.src_nstride = div_up(tn, kNpuNum) * 16u;
                store_d.src_cstride = 16u;
                store_d.src_hstride = 16u;
                store_d.src_wstride = 1;
                store_d.dst_nsize = 1;
                store_d.dst_csize = static_cast<uint16_t>(tn);
                store_d.dst_hsize = 1;
                store_d.dst_wsize = 1;
                store_d.dst_nstride = tn;
                store_d.dst_cstride = 1;
                store_d.dst_hstride = 1;
                store_d.dst_wstride = 1;
                store_d.src_addr = make_lmem_dma_addr(out_bf);
                store_d.dst_addr = make_tagged_addr(cfg.tag_act, cfg.offset_moe_out + static_cast<uint64_t>(h_abs) * 2ULL);
                st.emit_dma_tensor(store_d);

                lh += tn;
            }
        }
    }

    cmd_buf.emit_all_cores_barrier(msg++);
    return peak_lmem;
}

} // namespace

uint32_t emit_parallel_dense_moe_4core(MultiCoreCmdBuffer& cmd_buf,
                                       const ParallelDenseMoeConfig& cfg,
                                       uint16_t& msg) {
    if (cfg.hidden_size == 0 || (cfg.hidden_size % 64u) != 0 ||
        cfg.dense_ffn_size == 0 || (cfg.dense_ffn_size % 64u) != 0 ||
        cfg.moe_ffn_size == 0 || (cfg.moe_ffn_size % 64u) != 0 ||
        cfg.n_experts < 2u || cfg.top_k == 0 || cfg.top_k > cfg.n_experts) {
        throw std::invalid_argument("ParallelDenseMoeConfig: invalid dimensions");
    }

    uint32_t peak_lmem = 0;

    // 1. Dense Branch: [PreNorm1] -> Fused GLU FFN -> DownProj -> [PostNorm1] -> offset_dense_out
    uint64_t dense_in_off = cfg.offset_residual_in;
    if (cfg.has_dense_pre_norm) {
        RmsNormConfig rn;
        rn.M = 1u;
        rn.hidden = cfg.hidden_size;
        rn.eps = cfg.dense_pre_norm_eps;
        rn.has_weight = true;
        rn.tag_input = cfg.tag_act;
        rn.tag_weight = cfg.tag_weights;
        rn.tag_output = cfg.tag_act;
        rn.offset_input = cfg.offset_residual_in;
        rn.offset_weight = cfg.offset_dense_pre_norm_w;
        rn.offset_output = cfg.offset_norm_dense;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = msg++;
        peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, rn));
        dense_in_off = cfg.offset_norm_dense;
    }

    {
        Dq2FusedSwiGluConfig fg;
        fg.M = 1u;
        fg.K = cfg.hidden_size;
        fg.N = cfg.dense_ffn_size;
        fg.group_size = cfg.group_size;
        fg.gate_bits = cfg.dense_gate_bits;
        fg.up_bits = cfg.dense_up_bits;
        fg.act = cfg.dense_glu_act;
        fg.gate_sym_zp_bf16 = cfg.dense_gate_sym_zp;
        fg.up_sym_zp_bf16 = cfg.dense_up_sym_zp;
        fg.tag_input = cfg.tag_act;
        fg.tag_output = cfg.tag_act;
        fg.tag_weight = cfg.tag_weights;
        fg.tag_scale_zp = cfg.tag_weights;
        fg.offset_input = dense_in_off;
        fg.offset_output = cfg.offset_dense_act;
        fg.offset_gate_w = cfg.offset_dense_gate_w;
        fg.offset_gate_q = cfg.offset_dense_gate_q;
        fg.offset_up_w = cfg.offset_dense_up_w;
        fg.offset_up_q = cfg.offset_dense_up_q;
        fg.emit_barriers = false;
        peak_lmem = std::max(peak_lmem, emit_dq2_fused_swiglu_4core(cmd_buf, fg));
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    {
        Dq2MatMulConfig dm;
        dm.M = 1u;
        dm.K = cfg.dense_ffn_size;
        dm.N = cfg.hidden_size;
        dm.group_size = cfg.group_size;
        dm.weight_bits = cfg.dense_down_bits;
        dm.sym_zp_bf16 = cfg.dense_down_sym_zp;
        dm.tag_input = cfg.tag_act;
        dm.tag_output = cfg.tag_act;
        dm.tag_weight = cfg.tag_weights;
        dm.tag_scale_zp = cfg.tag_weights;
        dm.offset_input = cfg.offset_dense_act;
        dm.offset_output = cfg.offset_dense_out;
        dm.offset_weight = cfg.offset_dense_down_w;
        dm.offset_scale_zp = cfg.offset_dense_down_q;
        dm.emit_barriers = false;
        auto ti = emit_dq2_matmul_4core(cmd_buf, dm);
        peak_lmem = std::max(peak_lmem, ti.peak_lmem_bytes_per_lane);
        cmd_buf.emit_all_cores_barrier(msg++);
    }

    if (cfg.has_dense_post_norm) {
        RmsNormConfig pn;
        pn.M = 1u;
        pn.hidden = cfg.hidden_size;
        pn.eps = cfg.dense_post_norm_eps;
        pn.has_weight = true;
        pn.tag_input = cfg.tag_act;
        pn.tag_weight = cfg.tag_weights;
        pn.tag_output = cfg.tag_act;
        pn.offset_input = cfg.offset_dense_out;
        pn.offset_weight = cfg.offset_dense_post_norm_w;
        pn.offset_output = cfg.offset_dense_out;
        pn.emit_end_barrier = true;
        pn.barrier_msg_id = msg++;
        peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, pn));
    }

    // 2. Sparse MoE Branch: [PreNorm2] -> [RouterNorm] -> On-Chip Top-K -> 1-Launch GDMA_gather -> [PostNorm2]
    uint64_t moe_in_off = cfg.offset_residual_in;
    if (cfg.has_moe_pre_norm) {
        if (cfg.moe_shares_dense_pre_norm && cfg.has_dense_pre_norm) {
            moe_in_off = cfg.offset_norm_dense;
        } else {
            RmsNormConfig rn;
            rn.M = 1u;
            rn.hidden = cfg.hidden_size;
            rn.eps = cfg.moe_pre_norm_eps;
            rn.has_weight = true;
            rn.tag_input = cfg.tag_act;
            rn.tag_weight = cfg.tag_weights;
            rn.tag_output = cfg.tag_act;
            rn.offset_input = cfg.offset_residual_in;
            rn.offset_weight = cfg.offset_moe_pre_norm_w;
            rn.offset_output = cfg.offset_norm_moe;
            rn.emit_end_barrier = true;
            rn.barrier_msg_id = msg++;
            peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, rn));
            moe_in_off = cfg.offset_norm_moe;
        }
    }

    uint64_t router_in_off = moe_in_off;
    if (cfg.has_router_pre_norm) {
        RmsNormConfig rn;
        rn.M = 1u;
        rn.hidden = cfg.hidden_size;
        rn.eps = cfg.router_pre_norm_eps;
        rn.has_weight = cfg.router_pre_norm_has_weight;
        rn.weight_scale = cfg.router_in_scale;
        rn.tag_input = cfg.tag_act;
        rn.tag_weight = cfg.tag_weights;
        rn.tag_output = cfg.tag_act;
        rn.offset_input = cfg.offset_residual_in;
        rn.offset_weight = cfg.offset_router_pre_norm_w;
        rn.offset_output = cfg.offset_router_in;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = msg++;
        peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, rn));
        router_in_off = cfg.offset_router_in;
    }

    {
        MoeRouterTopKConfig rk;
        rk.hidden_size = cfg.hidden_size;
        rk.n_experts = cfg.n_experts;
        rk.top_k = cfg.top_k;
        rk.weight_is_quantized = cfg.router_weight_quantized;
        rk.weight_bits = cfg.router_bits;
        rk.group_size = cfg.group_size;
        rk.sym_zp_bf16 = cfg.router_sym_zp;
        rk.gating_func = cfg.gating_func;
        rk.normalize_weights = cfg.normalize_weights;
        rk.norm_eps = cfg.norm_eps;
        rk.clamp_min = cfg.clamp_min;
        rk.weights_scale = cfg.weights_scale;
        rk.has_exp_probs_bias = cfg.has_exp_probs_bias;
        rk.tag_input = cfg.tag_act;
        rk.tag_weight = cfg.tag_weights;
        rk.tag_scale_zp = cfg.tag_weights;
        rk.tag_aux = cfg.tag_aux;
        rk.tag_scratch = cfg.tag_act;
        rk.offset_input = router_in_off;
        rk.offset_weight = cfg.offset_router_w;
        rk.offset_scale_zp = cfg.offset_router_q;
        rk.offset_iota_u32 = cfg.offset_iota_u32;
        rk.offset_exp_probs_bias = cfg.offset_exp_probs_bias;
        rk.offset_router_scores = cfg.offset_router_scores;
        rk.offset_top_idx_eu = cfg.offset_top_idx_eu;
        rk.offset_top_w_eu = cfg.offset_top_w_eu;
        rk.emit_end_barrier = true;
        peak_lmem = std::max(peak_lmem, emit_moe_router_topk_4core(cmd_buf, rk, msg));
    }

    if (cfg.moe_glu_act == GluAct::Silu) {
        MoeFfnOnChipDecodeConfig mc;
        mc.hidden_size = cfg.hidden_size;
        mc.ffn_exp_size = cfg.moe_ffn_size;
        mc.n_experts = cfg.n_experts;
        mc.top_k = cfg.top_k;
        mc.group_size = cfg.group_size;
        mc.gate_bits = cfg.moe_gate_bits;
        mc.up_bits = cfg.moe_up_bits;
        mc.down_bits = cfg.moe_down_bits;
        mc.gate_sym_zp = cfg.moe_gate_sym_zp;
        mc.up_sym_zp = cfg.moe_up_sym_zp;
        mc.down_sym_zp = cfg.moe_down_sym_zp;
        mc.tag_weights = cfg.tag_weights;
        mc.gate_sliced = cfg.moe_gate_sliced;
        mc.up_sliced = cfg.moe_up_sliced;
        mc.down_sliced = cfg.moe_down_sliced;
        mc.tag_routing = cfg.tag_act;
        mc.offset_top_idx_eu = cfg.offset_top_idx_eu;
        mc.offset_top_w_eu = cfg.offset_top_w_eu;
        mc.has_shared_expert = false;
        mc.tag_act = cfg.tag_act;
        mc.offset_norm_x = moe_in_off;
        mc.offset_hidden = cfg.offset_moe_out;
        mc.offset_out = cfg.offset_moe_out;
        mc.offset_moe_swiglu = cfg.offset_moe_act;
        mc.fuse_residual_add = false;
        mc.emit_start_barrier = false;
        mc.emit_end_barrier = true;
        peak_lmem = std::max(peak_lmem, emit_moe_ffn_decode_onchip_4core(cmd_buf, mc, msg));
    } else {
        peak_lmem = std::max(peak_lmem, emit_onchip_moe_glu_decode_4core(cmd_buf, cfg, moe_in_off, msg));
    }

    if (cfg.has_moe_post_norm) {
        RmsNormConfig pn;
        pn.M = 1u;
        pn.hidden = cfg.hidden_size;
        pn.eps = cfg.moe_post_norm_eps;
        pn.has_weight = true;
        pn.tag_input = cfg.tag_act;
        pn.tag_weight = cfg.tag_weights;
        pn.tag_output = cfg.tag_act;
        pn.offset_input = cfg.offset_moe_out;
        pn.offset_weight = cfg.offset_moe_post_norm_w;
        pn.offset_output = cfg.offset_moe_out;
        pn.emit_end_barrier = true;
        pn.barrier_msg_id = msg++;
        peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, pn));
    }

    // 3. Combine Dense + MoE -> [Optional Combined PostNorm] -> [Optional Residual Add]
    {
        ResidualAddConfig ra;
        ra.M = 1u;
        ra.hidden = cfg.hidden_size;
        ra.tag_a = cfg.tag_act;
        ra.tag_b = cfg.tag_act;
        ra.tag_output = cfg.tag_act;
        ra.offset_a = cfg.offset_dense_out;
        ra.offset_b = cfg.offset_moe_out;
        ra.offset_output = cfg.offset_dense_out;
        ra.emit_end_barrier = (cfg.has_combined_post_norm || cfg.fuse_residual_add || cfg.emit_end_barrier);
        ra.barrier_msg_id = msg++;
        peak_lmem = std::max(peak_lmem, emit_residual_add_4core(cmd_buf, ra));
    }

    if (cfg.has_combined_post_norm) {
        RmsNormConfig cpn;
        cpn.M = 1u;
        cpn.hidden = cfg.hidden_size;
        cpn.eps = cfg.combined_post_norm_eps;
        cpn.has_weight = true;
        cpn.tag_input = cfg.tag_act;
        cpn.tag_weight = cfg.tag_weights;
        cpn.tag_output = cfg.tag_act;
        cpn.offset_input = cfg.offset_dense_out;
        cpn.offset_weight = cfg.offset_combined_post_norm_w;
        cpn.offset_output = cfg.offset_dense_out;
        cpn.emit_end_barrier = (cfg.fuse_residual_add || cfg.emit_end_barrier);
        cpn.barrier_msg_id = msg++;
        peak_lmem = std::max(peak_lmem, emit_rmsnorm_4core(cmd_buf, cpn));
    }

    if (cfg.fuse_residual_add) {
        ResidualAddConfig ra;
        ra.M = 1u;
        ra.hidden = cfg.hidden_size;
        ra.tag_a = cfg.tag_act;
        ra.tag_b = cfg.tag_act;
        ra.tag_output = cfg.tag_act;
        ra.offset_a = cfg.offset_residual_in;
        ra.offset_b = cfg.offset_dense_out;
        ra.offset_output = cfg.offset_hidden_out;
        ra.emit_end_barrier = cfg.emit_end_barrier;
        ra.barrier_msg_id = msg++;
        peak_lmem = std::max(peak_lmem, emit_residual_add_4core(cmd_buf, ra));
    }

    return peak_lmem;
}

// ============================================================================
// 5. Pure CPU FP32 References for Unit Testing & G3 ISA Emulation Verification
// ============================================================================

void cpu_ref_bidir_attention(const float* q, const float* k, const float* v,
                             const float* mask_f32, uint32_t S, uint32_t kv_bucket,
                             uint32_t n_heads, uint32_t n_kv_heads, uint32_t head_dim,
                             float scale, float* out) {
    const uint32_t gqa_ratio = n_heads / n_kv_heads;
    const uint32_t q_dim = n_heads * head_dim;
    const uint32_t kv_dim = n_kv_heads * head_dim;
    std::vector<float> scores(S);

    for (uint32_t qh = 0; qh < n_heads; ++qh) {
        const uint32_t kh = qh / gqa_ratio;
        for (uint32_t i = 0; i < S; ++i) {
            const float* qi = q + static_cast<size_t>(i) * q_dim + qh * head_dim;
            float max_s = -1e30f;
            for (uint32_t j = 0; j < S; ++j) {
                const float* kj = k + static_cast<size_t>(j) * kv_dim + kh * head_dim;
                float dot = 0.0f;
                for (uint32_t d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                float s = dot * scale + (mask_f32 ? mask_f32[static_cast<size_t>(i) * kv_bucket + j] : 0.0f);
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            for (uint32_t j = 0; j < S; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum_e += scores[j];
            }
            const float inv = 1.0f / sum_e;
            float* oi = out + static_cast<size_t>(i) * q_dim + qh * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                float acc = 0.0f;
                for (uint32_t j = 0; j < S; ++j) {
                    acc += (scores[j] * inv) * v[static_cast<size_t>(j) * kv_dim + kh * head_dim + d];
                }
                oi[d] = acc;
            }
        }
    }
}

void cpu_ref_gated_shortconv(const float* bcx, const float* conv_w_time_major,
                             float* conv_state_time_major,
                             uint32_t hidden, uint32_t conv_kernel,
                             uint32_t n_seqs, uint32_t n_seq_tokens,
                             bool has_state, float* out) {
    const uint32_t d_conv = conv_kernel - 1u;
    const uint32_t bcx_stride = 3u * hidden;
    std::vector<float> win((d_conv + n_seq_tokens) * hidden, 0.0f);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        float* st_s = conv_state_time_major ? (conv_state_time_major + static_cast<size_t>(s) * d_conv * hidden) : nullptr;
        if (has_state && st_s) {
            std::memcpy(win.data(), st_s, static_cast<size_t>(d_conv) * hidden * sizeof(float));
        } else {
            std::fill(win.begin(), win.begin() + static_cast<ptrdiff_t>(d_conv * hidden), 0.0f);
        }
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t m = s * n_seq_tokens + t;
            const float* row = bcx + static_cast<size_t>(m) * bcx_stride;
            const float* b = row;
            const float* x = row + 2u * hidden;
            float* dst = win.data() + static_cast<size_t>(d_conv + t) * hidden;
            for (uint32_t ch = 0; ch < hidden; ++ch) {
                dst[ch] = b[ch] * x[ch];
            }
        }
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t m = s * n_seq_tokens + t;
            const float* c = bcx + static_cast<size_t>(m) * bcx_stride + hidden;
            float* y = out + static_cast<size_t>(m) * hidden;
            for (uint32_t ch = 0; ch < hidden; ++ch) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < conv_kernel; ++k) {
                    acc += win[static_cast<size_t>(t + k) * hidden + ch] *
                           conv_w_time_major[static_cast<size_t>(k) * hidden + ch];
                }
                y[ch] = c[ch] * acc;
            }
        }
        if (has_state && st_s) {
            std::memcpy(st_s, win.data() + static_cast<size_t>(n_seq_tokens) * hidden,
                        static_cast<size_t>(d_conv) * hidden * sizeof(float));
        }
    }
}

void cpu_ref_gated_conv2d_dw(const float* proj, const float* conv_w_tap_major,
                             uint32_t grid_h, uint32_t grid_w, uint32_t hidden,
                             uint32_t kh, uint32_t kw, bool has_spatial_conv,
                             float* out) {
    const uint32_t S = grid_h * grid_w;
    const uint32_t proj_stride = 3u * hidden;
    std::vector<float> gated(static_cast<size_t>(S) * hidden, 0.0f);
    for (uint32_t i = 0; i < S; ++i) {
        const float* row = proj + static_cast<size_t>(i) * proj_stride;
        const float* first = row;
        const float* third = row + 2u * hidden;
        float* g = gated.data() + static_cast<size_t>(i) * hidden;
        for (uint32_t ch = 0; ch < hidden; ++ch) {
            g[ch] = first[ch] * third[ch];
        }
    }
    if (!has_spatial_conv) {
        for (uint32_t i = 0; i < S; ++i) {
            const float* mid = proj + static_cast<size_t>(i) * proj_stride + hidden;
            const float* g = gated.data() + static_cast<size_t>(i) * hidden;
            float* dst = out + static_cast<size_t>(i) * hidden;
            for (uint32_t ch = 0; ch < hidden; ++ch) {
                dst[ch] = mid[ch] * g[ch];
            }
        }
        return;
    }
    const int32_t pad_y = static_cast<int32_t>(kh / 2u);
    const int32_t pad_x = static_cast<int32_t>(kw / 2u);
    for (uint32_t y = 0; y < grid_h; ++y) {
        for (uint32_t x = 0; x < grid_w; ++x) {
            const uint32_t tok = y * grid_w + x;
            const float* mid = proj + static_cast<size_t>(tok) * proj_stride + hidden;
            float* dst = out + static_cast<size_t>(tok) * hidden;
            for (uint32_t ch = 0; ch < hidden; ++ch) {
                float acc = 0.0f;
                for (uint32_t ky = 0; ky < kh; ++ky) {
                    const int32_t yi = static_cast<int32_t>(y) + static_cast<int32_t>(ky) - pad_y;
                    if (yi < 0 || yi >= static_cast<int32_t>(grid_h)) continue;
                    for (uint32_t kx = 0; kx < kw; ++kx) {
                        const int32_t xi = static_cast<int32_t>(x) + static_cast<int32_t>(kx) - pad_x;
                        if (xi < 0 || xi >= static_cast<int32_t>(grid_w)) continue;
                        const uint32_t src_tok = static_cast<uint32_t>(yi) * grid_w + static_cast<uint32_t>(xi);
                        acc += gated[static_cast<size_t>(src_tok) * hidden + ch] *
                               conv_w_tap_major[static_cast<size_t>(ky * kw + kx) * hidden + ch];
                    }
                }
                dst[ch] = mid[ch] * acc;
            }
        }
    }
}

uint32_t emit_local_mix_lerp_4core(MultiCoreCmdBuffer& cmd_buf, const LocalMixLerpConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.hidden == 0 || (cfg.hidden % (num_cores * kNpuNum)) != 0) {
        throw std::invalid_argument("LocalMixLerpConfig: M > 0 and hidden must be multiple of (num_cores*16)");
    }

    const uint32_t H = cfg.hidden;
    const uint32_t H_core = H / num_cores;
    const uint32_t w_lane = H_core / kNpuNum;
    const uint32_t w_eu_f32 = align_up(w_lane, eu_elems(DmaFormat::Fp32));
    const uint32_t row_bf16_b = lmem_tensor_bytes(kNpuNum, w_lane, TiuPrec::Bf16);
    const uint32_t row_f32_b = lmem_tensor_bytes(kNpuNum, w_lane, TiuPrec::Fp32);

    auto calc_lmem = [&](uint32_t tb) -> uint32_t {
        return align64(row_f32_b) + 2u * align64(tb * row_bf16_b) + 2u * align64(tb * row_f32_b);
    };
    uint32_t t_blk = std::min<uint32_t>(cfg.M, 64u);
    while (t_blk > 1u && calc_lmem(t_blk) > kLaneSize) {
        t_blk = std::max<uint32_t>(1u, t_blk / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t w_lmem = alloc(row_f32_b);
    const uint32_t bf_a = alloc(t_blk * row_bf16_b);
    const uint32_t bf_c = alloc(t_blk * row_bf16_b);
    const uint32_t f_a = alloc(t_blk * row_f32_b);
    const uint32_t f_c = alloc(t_blk * row_f32_b);
    if (cur > kLaneSize) {
        throw std::runtime_error("LocalMixLerp LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        auto& st = cmd_buf.core(c);
        const uint32_t ch_base = c * H_core;
        st.emit_dma_tensor(
            make_s2l_2d(kNpuNum, w_lane, w_lane, DmaFormat::Fp32,
                        cfg.tag_weights, cfg.offset_mix_w + static_cast<uint64_t>(ch_base) * 4ULL, w_lmem));

        for (uint32_t t0 = 0; t0 < cfg.M; t0 += t_blk) {
            const uint32_t tb = std::min(t_blk, cfg.M - t0);
            const uint64_t elem_off = static_cast<uint64_t>(t0) * H + ch_base;
            st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          cfg.tag_act, cfg.offset_y_attn + elem_off * 2ULL, bf_a));
            st.emit_dma_tensor(make_s2l_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          cfg.tag_act, cfg.offset_y_conv + elem_off * 2ULL, bf_c));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_a, bf_a, tb);
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, f_c, bf_c, tb);
            // f_a = (y_attn - y_conv) * mix_w + y_conv
            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_a, f_c, tb);
            {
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
                mul.res0_addr = f_a;
                mul.opd0_addr = f_a;
                mul.opd1_addr = w_lmem;
                st.emit_ar(mul);
            }
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, f_a, f_c, f_a, tb);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, bf_a, f_a, tb);
            st.emit_dma_tensor(make_l2s_3d_16lane_strided(tb, w_lane, H, DmaFormat::Bf16,
                                                          bf_a, cfg.tag_act, cfg.offset_out + elem_off * 2ULL));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

uint32_t emit_value_residual_4core(MultiCoreCmdBuffer& cmd_buf, const ValueResidualConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.n_kv == 0 || cfg.n_kv_0 == 0 ||
        cfg.head_dim == 0 || (cfg.head_dim % 16u) != 0 ||
        cfg.z_stride < cfg.n_kv * (1u + cfg.n_kv_0)) {
        throw std::invalid_argument("ValueResidualConfig: invalid dimensions");
    }

    const uint32_t D = cfg.head_dim;
    const uint32_t n_kv = cfg.n_kv;
    const uint32_t n_kv_0 = cfg.n_kv_0;
    const uint32_t v_row_elems = n_kv * D;
    const uint32_t v0_row_elems = n_kv_0 * D;

    uint32_t max_g_len = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t g_start = (c * n_kv) / num_cores;
        const uint32_t g_end = ((c + 1u) * n_kv) / num_cores;
        if (g_end > g_start) max_g_len = std::max(max_g_len, g_end - g_start);
    }
    const uint32_t max_m_len = max_g_len * n_kv_0;

    // Tile tokens tb <= kNpuNum (16) so every token maps to one hardware lane (c = tb, div_up(c, 16) == 1)
    // and every per-head slice is strictly 64-byte aligned.
    // Vectorizing sigmoid over g_len and tanh+lambda over g_len*n_kv_0 outside the head loop slashes
    // TIU descriptor count by >12x, keeping single-core M=256 prefill well under the 20-bit cmd_id ceiling.
    const uint32_t tb_cap = std::min<uint32_t>(cfg.M, kNpuNum);
    const uint32_t d_bf_sz = align64(lmem_tensor_bytes(tb_cap, D, TiuPrec::Bf16));
    const uint32_t d_f_sz = align64(lmem_tensor_bytes(tb_cap, D, TiuPrec::Fp32));
    const uint32_t g_bf_sz = align64(lmem_tensor_bytes(tb_cap, max_g_len, TiuPrec::Bf16));
    const uint32_t g_f_sz = align64(lmem_tensor_bytes(tb_cap, max_g_len, TiuPrec::Fp32));
    const uint32_t m_bf_sz = align64(lmem_tensor_bytes(tb_cap, max_m_len, TiuPrec::Bf16));
    const uint32_t m_f_sz = align64(lmem_tensor_bytes(tb_cap, max_m_len, TiuPrec::Fp32));
    const uint32_t lam_1_sz = align64(lmem_tensor_bytes(1u, max_m_len, TiuPrec::Fp32));
    const uint32_t lam_bc_sz = align64(lmem_tensor_bytes(kNpuNum, max_m_len, TiuPrec::Fp32));
    const uint32_t tmp_sz = std::max(g_f_sz, m_f_sz);
    const uint32_t s_slot = align64(kEuBytes); // 64 bytes per [tb <= 16, 1] scalar slice

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t v0_bf = alloc(d_bf_sz);
    const uint32_t v0_f_base = alloc(n_kv_0 * d_f_sz);
    const uint32_t v_bf = alloc(d_bf_sz);
    const uint32_t acc_f = alloc(d_f_sz);
    const uint32_t prod_f = alloc(d_f_sz);
    const uint32_t g_vec_bf = alloc(g_bf_sz);
    const uint32_t g_vec_f = alloc(g_f_sz);
    const uint32_t g_slice_base = alloc(max_g_len * s_slot);
    const uint32_t m_vec_bf = alloc(m_bf_sz);
    const uint32_t m_vec_f = alloc(m_f_sz);
    const uint32_t m_slice_base = alloc(max_m_len * s_slot);
    const uint32_t lam_1 = alloc(lam_1_sz);
    const uint32_t lam_bc = alloc(lam_bc_sz);
    const uint32_t t0 = alloc(tmp_sz);
    const uint32_t t1 = alloc(tmp_sz);
    const uint32_t t2 = alloc(tmp_sz);
    const uint32_t t3 = alloc(tmp_sz);
    if (cur > kLaneSize) {
        throw std::runtime_error("ValueResidual LMEM exceeds 256 KiB/lane: " + std::to_string(cur));
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t g_start = (c * n_kv) / num_cores;
        const uint32_t g_end = ((c + 1u) * n_kv) / num_cores;
        if (g_start >= g_end) continue;
        const uint32_t g_len = g_end - g_start;
        const uint32_t m_len = g_len * n_kv_0;
        const uint32_t g_eu_f32 = align_up(g_len, eu_elems(DmaFormat::Fp32));
        const uint32_t m_eu_f32 = align_up(m_len, eu_elems(DmaFormat::Fp32));
        auto& st = cmd_buf.core(c);

        // Load lambda[g_start..g_end-1, 0..n_kv_0-1] once per core and broadcast across all 16 lanes
        st.emit_dma_tensor(make_s2l_2d(
            1u, m_len, m_len, DmaFormat::Fp32, cfg.tag_lambda,
            cfg.offset_lambda + static_cast<uint64_t>(g_start) * n_kv_0 * 4ULL, lam_1));
        emit_lane_bcast(st, TiuPrec::Fp32, m_len, lam_bc, lam_1);

        for (uint32_t m0 = 0; m0 < cfg.M; m0 += tb_cap) {
            const uint32_t tb = std::min(tb_cap, cfg.M - m0);

            // 1. Load all n_kv_0 anchor value heads v0[m0..m0+tb-1, h, 0..D-1] once per token tile
            for (uint32_t h = 0; h < n_kv_0; ++h) {
                const uint64_t v0_off =
                    cfg.offset_v0 + (static_cast<uint64_t>(m0) * v0_row_elems + h * D) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tb, D, v0_row_elems, DmaFormat::Bf16,
                                               cfg.tag_act, v0_off, v0_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tb, D,
                             v0_f_base + h * d_f_sz, v0_bf);
            }

            // 2. Vectorized gate = gate_scale * sigmoid(z_gate * z_scale) for all g_len heads at once
            {
                const uint64_t zg_off =
                    cfg.offset_z + (static_cast<uint64_t>(m0) * cfg.z_stride + g_start) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tb, g_len, cfg.z_stride, DmaFormat::Bf16,
                                               cfg.tag_act, zg_off, g_vec_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tb, g_len, g_vec_f, g_vec_bf);
                if (cfg.z_scale != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tb, g_len, g_vec_f, g_vec_f,
                                  f32_bits(cfg.z_scale));
                }
                emit_lmem_fp32_sigmoid(st, tb, g_len, g_vec_f, g_vec_f, t0, t1, t2, t3);
                if (cfg.gate_scale != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tb, g_len, g_vec_f, g_vec_f,
                                  f32_bits(cfg.gate_scale));
                }
                // L2L unpack [1, tb, 1, g_len] -> [g_len, tb, 1, 1] at 64B-aligned slices
                DmaTensorDesc ug;
                ug.stride_enable = 1;
                ug.src_data_format = DmaFormat::Fp32;
                ug.src_nsize = static_cast<uint16_t>(g_len);
                ug.src_csize = static_cast<uint16_t>(tb);
                ug.src_hsize = 1;
                ug.src_wsize = 1;
                ug.src_nstride = 1;
                ug.src_cstride = g_eu_f32;
                ug.src_hstride = g_eu_f32;
                ug.src_wstride = 1;
                ug.dst_nsize = static_cast<uint16_t>(g_len);
                ug.dst_csize = static_cast<uint16_t>(tb);
                ug.dst_hsize = 1;
                ug.dst_wsize = 1;
                ug.dst_nstride = s_slot / 4u;
                ug.dst_cstride = s_slot / 4u;
                ug.dst_hstride = s_slot / 4u;
                ug.dst_wstride = 1;
                ug.src_addr = make_lmem_dma_addr(g_vec_f);
                ug.dst_addr = make_lmem_dma_addr(g_slice_base);
                st.emit_dma_tensor(ug);
            }

            // 3. Vectorized mix = tanh(z_mix * z_scale) + lambda for all g_len * n_kv_0 pairs at once
            {
                const uint64_t zm_off =
                    cfg.offset_z +
                    (static_cast<uint64_t>(m0) * cfg.z_stride + n_kv + g_start * n_kv_0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tb, m_len, cfg.z_stride, DmaFormat::Bf16,
                                               cfg.tag_act, zm_off, m_vec_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tb, m_len, m_vec_f, m_vec_bf);
                if (cfg.z_scale != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tb, m_len, m_vec_f, m_vec_f,
                                  f32_bits(cfg.z_scale));
                }
                emit_lmem_fp32_tanh(st, tb, m_len, m_vec_f, m_vec_f, t0, t1, t2, t3);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tb, m_len, m_vec_f, m_vec_f, lam_bc);
                // L2L unpack [1, tb, 1, m_len] -> [m_len, tb, 1, 1] at 64B-aligned slices
                DmaTensorDesc um;
                um.stride_enable = 1;
                um.src_data_format = DmaFormat::Fp32;
                um.src_nsize = static_cast<uint16_t>(m_len);
                um.src_csize = static_cast<uint16_t>(tb);
                um.src_hsize = 1;
                um.src_wsize = 1;
                um.src_nstride = 1;
                um.src_cstride = m_eu_f32;
                um.src_hstride = m_eu_f32;
                um.src_wstride = 1;
                um.dst_nsize = static_cast<uint16_t>(m_len);
                um.dst_csize = static_cast<uint16_t>(tb);
                um.dst_hsize = 1;
                um.dst_wsize = 1;
                um.dst_nstride = s_slot / 4u;
                um.dst_cstride = s_slot / 4u;
                um.dst_hstride = s_slot / 4u;
                um.dst_wstride = 1;
                um.src_addr = make_lmem_dma_addr(m_vec_f);
                um.dst_addr = make_lmem_dma_addr(m_slice_base);
                st.emit_dma_tensor(um);
            }

            // 4. Per-head weighted sum: v_out[g] = gate[g] * v_in[g] + sum_h mix[g, h] * v0[h]
            for (uint32_t g = g_start; g < g_end; ++g) {
                const uint32_t gi = g - g_start;
                const uint64_t v_off =
                    cfg.offset_v_in + (static_cast<uint64_t>(m0) * v_row_elems + g * D) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tb, D, v_row_elems, DmaFormat::Bf16,
                                               cfg.tag_act, v_off, v_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tb, D, acc_f, v_bf);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tb, D, acc_f, acc_f,
                                g_slice_base + gi * s_slot);
                for (uint32_t h = 0; h < n_kv_0; ++h) {
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tb, D, prod_f,
                                    v0_f_base + h * d_f_sz,
                                    m_slice_base + (gi * n_kv_0 + h) * s_slot);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tb, D, acc_f, acc_f, prod_f);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tb, D, v_bf, acc_f);
                const uint64_t vout_off =
                    cfg.offset_v_out + (static_cast<uint64_t>(m0) * v_row_elems + g * D) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(tb, D, v_row_elems, DmaFormat::Bf16,
                                               v_bf, cfg.tag_act, vout_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

void cpu_ref_local_mix_lerp(const float* y_attn, const float* y_conv, const float* mix_w,
                            uint32_t M, uint32_t hidden, float* out) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t ch = 0; ch < hidden; ++ch) {
            const size_t idx = static_cast<size_t>(m) * hidden + ch;
            out[idx] = y_conv[idx] + (y_attn[idx] - y_conv[idx]) * mix_w[ch];
        }
    }
}

void cpu_ref_value_residual(const float* v_in, const float* v0, const float* z, const float* lambda,
                            uint32_t M, uint32_t n_kv, uint32_t n_kv_0, uint32_t head_dim,
                            uint32_t z_stride, float z_scale, float gate_scale, float* v_out) {
    for (uint32_t m = 0; m < M; ++m) {
        const float* zm = z + static_cast<size_t>(m) * z_stride;
        for (uint32_t g = 0; g < n_kv; ++g) {
            const float zg = zm[g] * z_scale;
            const float gate = gate_scale / (1.0f + std::exp(-zg));
            for (uint32_t d = 0; d < head_dim; ++d) {
                float acc = gate * v_in[(static_cast<size_t>(m) * n_kv + g) * head_dim + d];
                for (uint32_t h = 0; h < n_kv_0; ++h) {
                    const float zmh = zm[n_kv + g * n_kv_0 + h] * z_scale;
                    const float mix = std::tanh(zmh) + lambda[static_cast<size_t>(g) * n_kv_0 + h];
                    acc += mix * v0[(static_cast<size_t>(m) * n_kv_0 + h) * head_dim + d];
                }
                v_out[(static_cast<size_t>(m) * n_kv + g) * head_dim + d] = acc;
            }
        }
    }
}

} // namespace cv84x6
