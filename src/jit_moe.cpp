#include "bounded_cache.hpp"
#include "pointwise.hpp"
#include "indexed_load.hpp"
#include "parallel.hpp"
#include "cv84x6/jit_moe.hpp"
#include "cv84x6/jit_c2c.hpp"
#include "cv84x6/gguf.hpp"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

namespace cv84x6 {

namespace {

// Scores are contiguous FP32. Compare absolute bit patterns to +Inf so
// that either sign of infinity and every NaN payload fail before selection.
inline bool finite_scores(const float* row, size_t count) {
#if defined(__aarch64__)
    uint32x4_t max0 = vdupq_n_u32(0), max1 = max0;
    const auto mask = vdupq_n_u32(0x7fffffffu);
    while (count >= 8) {
        max0 = vmaxq_u32(max0, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(row)), mask));
        max1 = vmaxq_u32(max1, vandq_u32(vreinterpretq_u32_f32(vld1q_f32(row + 4)), mask));
        row += 8;
        count -= 8;
    }
    if (vmaxvq_u32(vmaxq_u32(max0, max1)) >= 0x7f800000u) return false;
#endif
    return std::all_of(row, row + count, [](float v) { return std::isfinite(v); });
}

inline uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline uint32_t align64(uint32_t x) {
    return align_up(x, 64u);
}

inline uint32_t bf16_eu_stride(uint32_t w) {
    return align_up(w, kEuBytes / 2u); // 16
}

inline uint32_t f32_eu_stride(uint32_t w) {
    return align_up(w, kEuBytes / 4u); // 8
}

inline uint32_t u8_eu_stride(uint32_t w) {
    return align_up(w, kEuBytes); // 32
}

inline uint32_t plane0_k_bytes(uint32_t K, uint32_t bits) {
    if (bits == 16u) return K * 2u;
    return (bits == 8u) ? K : (K / 2u);
}

inline uint32_t plane1_k_bytes(uint32_t K, uint32_t bits) {
    if (bits == 5u) return K / 8u;
    if (bits == 6u) return K / 4u;
    return 0u;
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

inline uint32_t lmem_bytes(uint32_t c, uint32_t w, TiuPrec p) {
    uint32_t eb = (p == TiuPrec::Fp32 || p == TiuPrec::Int32) ? 4u
                : (p == TiuPrec::Bf16 || p == TiuPrec::Int16) ? 2u : 1u;
    uint32_t w_eu = align_up(w, kEuBytes / eb);
    return align64(div_up(c, kNpuNum) * w_eu * eb);
}

void partition_cores(uint32_t total, uint32_t num_cores,
                     uint32_t start[kCoreNum], uint32_t len[kCoreNum],
                     bool prefer_multiple_16 = true) {
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        start[c] = 0;
        len[c] = 0;
    }
    uint32_t pos = 0;
    if (prefer_multiple_16 && total >= num_cores * kNpuNum && (total % kNpuNum) == 0) {
        uint32_t blocks = total / kNpuNum;
        uint32_t base = blocks / num_cores;
        uint32_t rem = blocks % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t l = (base + (c < rem ? 1u : 0u)) * kNpuNum;
            start[c] = pos;
            len[c] = l;
            pos += l;
        }
    } else {
        uint32_t base = total / num_cores;
        uint32_t rem = total % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t l = base + (c < rem ? 1u : 0u);
            start[c] = pos;
            len[c] = l;
            pos += l;
        }
    }
    assert(pos == total);
}

DmaTensorDesc make_s2l_2d(uint32_t rows, uint32_t cols, uint32_t ddr_stride,
                          DmaFormat fmt, uint8_t tag, uint64_t g_off, uint32_t l_off) {
    uint32_t w_eu = align_up(cols, eu_elems(fmt));
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(rows);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(cols);
    d.src_nstride = rows * ddr_stride;
    d.src_cstride = ddr_stride;
    d.src_hstride = ddr_stride;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(rows);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(cols);
    d.dst_nstride = div_up(rows, kNpuNum) * w_eu;
    d.dst_cstride = w_eu;
    d.dst_hstride = w_eu;
    d.dst_wstride = 1;

    d.src_addr = make_tagged_addr(tag, g_off);
    d.dst_addr = make_lmem_dma_addr(l_off);
    return d;
}

DmaTensorDesc make_l2s_2d(uint32_t rows, uint32_t cols, uint32_t ddr_stride,
                          DmaFormat fmt, uint32_t l_off, uint8_t tag, uint64_t g_off) {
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
    d.dst_nstride = rows * ddr_stride;
    d.dst_cstride = ddr_stride;
    d.dst_hstride = ddr_stride;
    d.dst_wstride = 1;

    d.src_addr = make_lmem_dma_addr(l_off);
    d.dst_addr = make_tagged_addr(tag, g_off);
    return d;
}

inline uint32_t gcd_u32(uint32_t a, uint32_t b) {
    while (b != 0) {
        uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

DmaTensorDesc make_s2l_scale_zp(uint32_t tn, uint32_t ng_tile, uint32_t ng_total,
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

    const uint64_t elem_b = sym2b ? 2ULL : 4ULL;
    const uint64_t byte_off = (static_cast<uint64_t>(n_off) * ng_total + grp_off) * elem_b;
    d.src_addr = make_tagged_addr(tag_q, off_q + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_2d_lane_major(uint32_t tn, uint32_t slice_n, uint32_t row_bytes,
                                     uint8_t tag, uint64_t g_off, uint32_t l_off) {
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

    d.src_addr = make_tagged_addr(tag, g_off);
    d.dst_addr = make_lmem_dma_addr(l_off);
    return d;
}

DmaTensorDesc make_s2l_scale_zp_lane_major(uint32_t tn, uint32_t slice_n, uint32_t ng_total,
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

DmaGatherDesc make_s2l_gather_weight(uint32_t tn, uint32_t row_bytes,
                                     uint64_t expert_stride, uint32_t n_experts,
                                     uint8_t tag_w, uint64_t slice_base_off,
                                     uint32_t ln_in_slice,
                                     uint32_t idx_lmem_addr, uint32_t dst_lmem,
                                     uint32_t lane_major_slice_n = 0) {
    assert((row_bytes % 4u) == 0);
    const uint32_t row_u32 = row_bytes / 4u;
    const uint32_t dst_cstr_u32 = u8_eu_stride(row_bytes) / 4u;
    if (!expert_stride || expert_stride % 4u || expert_stride / 4u > UINT16_MAX ||
        !n_experts || n_experts > UINT16_MAX)
        throw std::invalid_argument("unrepresentable expert weight gather stride");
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

DmaGatherDesc make_s2l_gather_scale(uint32_t tn, uint32_t ng,
                                    uint64_t expert_stride, uint32_t n_experts,
                                    uint16_t sym_zp_bf16,
                                    uint8_t tag_q, uint64_t slice_base_off,
                                    uint32_t ln_in_slice,
                                    uint32_t idx_lmem_addr, uint32_t dst_lmem,
                                    uint32_t lane_major_slice_n = 0) {
    const bool sym2b = (sym_zp_bf16 != 0);
    const uint64_t elem_b = sym2b ? 2ULL : 4ULL;
    if (!expert_stride || expert_stride % elem_b || expert_stride / elem_b > UINT16_MAX ||
        !n_experts || n_experts > UINT16_MAX)
        throw std::invalid_argument("unrepresentable expert scale gather stride");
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

CwBcDesc make_wc_ts_1d(uint32_t tn, uint32_t src_lmem, uint32_t dst_lmem,
                       TiuPrec prec = TiuPrec::Bf16) {
    CwBcDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 5;
    d.tsk_eu_typ = CwBcEuType::WcTs;
    d.opt_res0_prec = prec;
    d.res0_n = 1;
    d.res0_c = 1;
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(tn);
    d.opd0_c = static_cast<uint16_t>(tn);
    d.opd0_w = 1;
    d.opd0_addr = src_lmem;
    d.res0_addr = dst_lmem;
    return d;
}

void emit_ar_bin(CoreCmdStream& st, ArEuType op, TiuPrec prec,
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

void emit_ar_const(CoreCmdStream& st, ArEuType op, TiuPrec prec,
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

void emit_ar_bcast_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1_col) {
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

void emit_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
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

DmaTensorDesc make_s2l_3d_16lane(uint32_t n_rows, uint32_t w_lane,
                                 DmaFormat fmt, uint8_t tag, uint64_t g_off, uint32_t l_off) {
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

    d.src_addr = make_tagged_addr(tag, g_off);
    d.dst_addr = make_lmem_dma_addr(l_off);
    return d;
}

DmaTensorDesc make_l2s_3d_16lane(uint32_t n_rows, uint32_t w_lane,
                                 DmaFormat fmt, uint32_t l_off, uint8_t tag, uint64_t g_off) {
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
    d.dst_addr = make_tagged_addr(tag, g_off);
    return d;
}

void emit_lane_bcast_f32(CoreCmdStream& st, uint32_t w, uint32_t dst_bc, uint32_t src_lane0) {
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

void emit_ar_zero_f32(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t addr) {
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
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = addr;
    a.opd0_addr = addr;
    a.opd1_addr = 0u;
    st.emit_ar(a);
}

void emit_reduce_w(CoreCmdStream& st, ReduceEuType op, TiuPrec prec,
                   uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ReduceDesc r;
    r.tsk_eu_typ = op;
    r.opt_res0_prec = prec;
    r.opt_opd0_prec = prec;
    r.res0_n = 1;
    r.res0_c = static_cast<uint16_t>(c);
    r.res0_w = 1;
    r.opd0_n = 1;
    r.opd0_c = static_cast<uint16_t>(c);
    r.opd0_w = static_cast<uint16_t>(w);
    r.res0_addr = dst;
    r.opd0_addr = src;
    st.emit_reduce(r);
}

// Compute exact FP32 Softmax along W on LMEM tensor [c, w] in-place (x -> out).
void emit_lmem_fp32_softmax(CoreCmdStream& st, uint32_t c, uint32_t w,
                            uint32_t x_addr, uint32_t out_addr,
                            uint32_t red_col, uint32_t t0, uint32_t t1, uint32_t t2) {
    // 1. max_val[c, 1] = reduce_max(x, axis=w)
    emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, c, w, red_col, x_addr);
    // 2. out = exp(x - max_val)
    emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, c, w, out_addr, x_addr, red_col);
    emit_lmem_fp32_exp(st, c, w, out_addr, out_addr, t0, t1, t2);
    // 3. sum_val[c, 1] = reduce_sum(out, axis=w)
    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, c, w, red_col, out_addr);
    // 4. out = out / sum_val
    emit_ar_bcast_w(st, ArEuType::Div, TiuPrec::Fp32, c, w, out_addr, out_addr, red_col);
}

// Reuse the router's dead X and softmax scratch. Each channel is one token.
// Keep probabilities as FP32 and perform the double-precision normalization
// in the same order as the dense host implementation.
void emit_selected_rows(CoreCmdStream& st, const MoeRouterConfig& cfg, uint32_t tm, uint32_t m_abs,
                        uint32_t probs, uint32_t cand, uint32_t iota, uint32_t packed, uint32_t slots) {
    const uint32_t e = cfg.n_experts, k = cfg.select_k, width = 2 * k + 1;
    const uint32_t stride = div_up(tm, kNpuNum) * kEuBytes;
    const auto slot = [&](uint32_t i) { return slots + i * stride; };
    st.emit_dma_tensor(make_s2l_2d(tm, e, 0, DmaFormat::Int32, cfg.tag_output, cfg.offset_iota_u32, iota));
    // A NaN in an unselected score must not silently disappear.
    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, e, slot(2*k), probs);
    for (uint32_t j = 0; j < k; ++j) {
        emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, tm, e, slot(k+j), probs);
        CmpDesc eq;
        eq.short_opd1_str = ShortStride::UserStride;
        eq.opd1_c_str = kEuBytes / 4;
        eq.res0_c = static_cast<uint16_t>(tm);
        eq.res0_w = static_cast<uint16_t>(e);
        eq.opd0_addr = probs;
        eq.opd1_addr = slot(k+j);
        eq.opd2_addr = iota;
        eq.opt_opd3_const = 1;
        eq.opd3_addr = e - 1;
        eq.res0_addr = cand;
        st.emit_cmp(eq);
        // Ascending expert id for all ties including all-equal input rows.
        emit_reduce_w(st, ReduceEuType::Min, TiuPrec::Int32, tm, e, slot(j), cand);
        if (j + 1 == k) break;
        eq.opt_opd0_prec = TiuPrec::Int32;
        eq.opt_opd2_prec = TiuPrec::Fp32;
        eq.opd0_addr = iota;
        eq.opd1_addr = slot(j);
        eq.opt_opd2_const = 1;
        eq.opd2_addr = f32_bits(-1.0f);
        eq.opt_opd3_const = 0;
        eq.opd3_addr = probs;
        eq.res0_addr = probs;
        st.emit_cmp(eq);
    }
    // Copy as integers so that small IDs are never interpreted as denormals.
    ArDesc pk;
    pk.tsk_eu_typ = ArEuType::Copy;
    pk.tsk_opd_num = 1;
    pk.opt_res0_prec = pk.opt_opd0_prec = TiuPrec::Int32;
    pk.short_res0_str = pk.short_opd0_str = ShortStride::UserStride;
    pk.res0_c = static_cast<uint16_t>(tm);
    pk.res0_h = static_cast<uint16_t>(width);
    pk.res0_w = 1;
    pk.res0_addr = packed;
    pk.opd0_addr = slots;
    pk.res0_c_str = f32_eu_stride(width);
    pk.res0_h_str = pk.res0_w_str = 1;
    pk.opd0_c_str = kEuBytes / 4;
    pk.opd0_h_str = stride / 4;
    pk.opd0_w_str = 1;
    st.emit_ar(pk);
    st.emit_dma_tensor(make_l2s_2d(tm, width, width, DmaFormat::Int32, packed, cfg.tag_output,
                                  cfg.offset_output + uint64_t(m_abs) * width * 4),
                       PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
}

thread_local uint32_t tl_moe_pool_slot = 0u;
thread_local bool tl_moe_pool_split = false;

detail::WorkerPool& get_moe_4core_pool() {
    static std::array<detail::WorkerPool, 2> pools;
    return pools[tl_moe_pool_slot & 1u];
}

uint32_t get_moe_route_workers() noexcept {
    if (tl_moe_pool_split) return kCoreNum;
    return detail::WorkerPool::host_workers();
}

} // namespace

MoeWorkerPoolSlotGuard::MoeWorkerPoolSlotGuard(uint32_t slot, bool enable_split) noexcept
    : prev_slot_(tl_moe_pool_slot), prev_split_(tl_moe_pool_split) {
    if (enable_split) {
        tl_moe_pool_slot = slot & 1u;
        tl_moe_pool_split = true;
    }
}

MoeWorkerPoolSlotGuard::~MoeWorkerPoolSlotGuard() noexcept {
    tl_moe_pool_slot = prev_slot_;
    tl_moe_pool_split = prev_split_;
}

int current_worker_pool_slot() noexcept {
    return tl_moe_pool_split ? static_cast<int>(tl_moe_pool_slot & 1u) : -1;
}

// ============================================================================
// Exact GGML-Compatible Top-K Routing + Bucketing
// ============================================================================

static void bucket_selected_experts(MoeRouteResult& res, uint32_t E, uint32_t cap_tm) {
    const uint32_t M = res.M, K = res.top_k;
    // Flat 2-pass counting sort bucketing (zero per-expert vector heap allocations!)
    const size_t total_pairs = static_cast<size_t>(M) * K;
    std::vector<uint32_t> counts(E, 0u);
    for (size_t i = 0; i < total_pairs; ++i) {
        counts[res.expert_ids[i]]++;
    }
    std::vector<uint32_t> cursors(E, 0u);
    uint32_t row_cursor = 0;
    res.buckets.reserve(std::min<size_t>(E, total_pairs));
    for (uint32_t e = 0; e < E; ++e) {
        cursors[e] = row_cursor;
        uint32_t cnt_e = counts[e];
        if (cnt_e == 0) continue;
        for (uint32_t off = 0; off < cnt_e; off += cap_tm) {
            uint32_t cnt = std::min(cap_tm, cnt_e - off);
            res.buckets.push_back(MoeExpertBucket{e, row_cursor + off, cnt});
        }
        row_cursor += cnt_e;
    }
    assert(row_cursor == total_pairs);

    res.gather_tok.resize(total_pairs);
    res.scatter_pos.resize(total_pairs);
    for (uint32_t m = 0; m < M; ++m) {
        const size_t base = static_cast<size_t>(m) * K;
        for (uint32_t k = 0; k < K; ++k) {
            const uint32_t e = res.expert_ids[base + k];
            const uint32_t pos = cursors[e]++;
            res.gather_tok[pos] = m;
            res.scatter_pos[base + k] = pos;
        }
    }
}

MoeRouteResult moe_bucket_topk(const void* ids, const void* weights, uint32_t M,
                               uint32_t n_experts, uint32_t top_k, uint32_t max_bucket_tm) {
    if (!ids || !weights || !M || !top_k || top_k > n_experts || !max_bucket_tm ||
        M > UINT32_MAX / top_k) {
        throw std::invalid_argument("moe_bucket_topk: invalid input");
    }
    MoeRouteResult res;
    res.M = M;
    res.top_k = top_k;
    const size_t count = static_cast<size_t>(M) * top_k;
    res.expert_ids.resize(count);
    res.expert_weights.resize(count);
    for (size_t i = 0; i < count; ++i) {
        std::memcpy(&res.expert_ids[i], static_cast<const uint8_t*>(ids) + i * kEuBytes, 4);
        std::memcpy(&res.expert_weights[i], static_cast<const uint8_t*>(weights) + i * kEuBytes, 4);
        if (res.expert_ids[i] >= n_experts || !std::isfinite(res.expert_weights[i])) {
            throw std::domain_error("moe_bucket_topk: invalid expert id or weight");
        }
    }
    bucket_selected_experts(res, n_experts, max_bucket_tm);
    return res;
}

static void normalize_row(float* w_out, uint32_t K, const MoeRoutingParams& params) {
    if (params.normalize_weights) {
        double sum = 0.0;
        for (uint32_t k = 0; k < K; ++k) sum += static_cast<double>(w_out[k]);
        double denom = (params.norm_eps > 0.0f)
                           ? (sum + static_cast<double>(params.norm_eps))
                           : std::max(sum, static_cast<double>(params.clamp_min));
        if (!(denom > 0.0)) throw std::domain_error("moe_route_tokens: invalid normalization");
        float inv = static_cast<float>(1.0 / denom);
        for (uint32_t k = 0; k < K; ++k) w_out[k] *= inv;
    }

    if (params.weights_scale != 0.0f && params.weights_scale != 1.0f) {
        for (uint32_t k = 0; k < K; ++k) w_out[k] *= params.weights_scale;
    }
    for (uint32_t k = 0; k < K; ++k) {
        if (!std::isfinite(w_out[k])) throw std::domain_error("moe_route_tokens: invalid weight");
    }
}

MoeRouteResult moe_route_selected(const void* rows, uint32_t M, const MoeRoutingParams& params,
                                  uint32_t max_bucket_tm, const float* down_exps_scale) {
    const uint32_t K = params.top_k, E = params.n_experts;
    if (!rows || !M || !K || K > 16 || K > E || !max_bucket_tm || M > UINT32_MAX / K ||
        !std::isfinite(params.norm_eps) || !std::isfinite(params.clamp_min) ||
        !std::isfinite(params.weights_scale) ||
        (params.gating_func != MoeGatingFunc::Softmax && params.gating_func != MoeGatingFunc::Sigmoid)) {
        throw std::invalid_argument("moe_route_selected: invalid parameters");
    }
    MoeRouteResult res;
    res.M = M;
    res.top_k = K;
    res.expert_ids.resize(size_t(M) * K);
    res.expert_weights.resize(size_t(M) * K);
    const auto* bytes = static_cast<const uint8_t*>(rows);
    for (uint32_t m = 0; m < M; ++m, bytes += (2 * K + 1) * sizeof(float)) {
        auto* ids = res.expert_ids.data() + size_t(m) * K;
        auto* weights = res.expert_weights.data() + size_t(m) * K;
        std::memcpy(ids, bytes, K * sizeof(uint32_t));
        std::memcpy(weights, bytes + K * sizeof(float), K * sizeof(float));
        float total;
        std::memcpy(&total, bytes + 2 * K * sizeof(float), sizeof(float));
        if (!std::isfinite(total) || total < 0.0f) throw std::domain_error("invalid router sum");
        for (uint32_t j = 0; j < K; ++j) {
            if (ids[j] >= E || !(weights[j] >= 0.0f) || weights[j] > 1.0f ||
                (j && (weights[j-1] < weights[j] ||
                       (weights[j-1] == weights[j] && ids[j-1] >= ids[j]))))
                throw std::domain_error("invalid router selection");
        }
        normalize_row(weights, K, params);
        if (down_exps_scale != nullptr) {
            for (uint32_t j = 0; j < K; ++j) {
                weights[j] *= down_exps_scale[ids[j]];
                if (!std::isfinite(weights[j])) throw std::domain_error("moe_route_selected: invalid scaled weight");
            }
        }
    }
    bucket_selected_experts(res, E, max_bucket_tm);
    return res;
}

MoeRouteResult moe_route_tokens(const float* scores_f32,
                                uint32_t M,
                                const MoeRoutingParams& params,
                                bool scores_are_probs,
                                const float* exp_probs_bias,
                                uint32_t max_bucket_tm,
                                const float* down_exps_scale) {
    if (!scores_f32 || !M || !params.top_k || params.top_k > params.n_experts ||
        M > UINT32_MAX / params.top_k || !std::isfinite(params.norm_eps) ||
        !std::isfinite(params.clamp_min) || !std::isfinite(params.weights_scale)) {
        throw std::invalid_argument("moe_route_tokens: invalid M / n_experts / top_k");
    }
    const uint32_t E = params.n_experts;
    const uint32_t K = params.top_k;
    const uint32_t cap_tm = std::max<uint32_t>(1u, max_bucket_tm);

    MoeRouteResult res;
    res.M = M;
    res.top_k = K;
    res.expert_ids.resize(static_cast<size_t>(M) * K);
    res.expert_weights.resize(static_cast<size_t>(M) * K);

    auto process_range = [&](uint32_t m_beg, uint32_t m_end) {
        if (m_beg >= m_end) return;
        std::vector<float> probs(E);
        std::vector<float> sel(E);
        std::vector<uint32_t> order;
        if (K > 16u) order.resize(E);

        for (uint32_t m = m_beg; m < m_end; ++m) {
            const float* row = scores_f32 + static_cast<size_t>(m) * E;
            if (!finite_scores(row, E)) {
                throw std::domain_error("moe_route_tokens: non-finite router score");
            }
            const float* probs_ptr = row;
            if (!scores_are_probs) {
                if (params.gating_func == MoeGatingFunc::Softmax) {
                    float max_v = row[0];
                    for (uint32_t e = 1; e < E; ++e) {
                        if (row[e] > max_v) max_v = row[e];
                    }
                    double sum = 0.0;
                    for (uint32_t e = 0; e < E; ++e) {
                        float v = std::exp(row[e] - max_v);
                        probs[e] = v;
                        sum += static_cast<double>(v);
                    }
                    float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                    for (uint32_t e = 0; e < E; ++e) probs[e] *= inv;
                    probs_ptr = probs.data();
                } else if (params.gating_func == MoeGatingFunc::Sigmoid) {
                    for (uint32_t e = 0; e < E; ++e) {
                        probs[e] = 1.0f / (1.0f + std::exp(-row[e]));
                    }
                    probs_ptr = probs.data();
                }
            }

            const float* sel_ptr = probs_ptr;
            if (exp_probs_bias != nullptr) {
                for (uint32_t e = 0; e < E; ++e) {
                    sel[e] = probs_ptr[e] + exp_probs_bias[e];
                    if (!std::isfinite(sel[e])) throw std::domain_error("moe_route_tokens: invalid biased score");
                }
                sel_ptr = sel.data();
            }

            uint32_t* id_out = res.expert_ids.data() + static_cast<size_t>(m) * K;
            float* w_out = res.expert_weights.data() + static_cast<size_t>(m) * K;

            if (K <= 16u) {
                // Fast exact insertion-maintained top-K (zero indirect partial_sort, identical tie-break!)
                float tv[16];
                uint32_t ti[16];
                for (uint32_t k = 0; k < K; ++k) {
                    float v = sel_ptr[k];
                    uint32_t pos = k;
                    while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && k < ti[pos - 1]))) {
                        tv[pos] = tv[pos - 1];
                        ti[pos] = ti[pos - 1];
                        --pos;
                    }
                    tv[pos] = v;
                    ti[pos] = k;
                }
                float min_v = tv[K - 1];
                for (uint32_t e = K; e < E; ++e) {
                    float v = sel_ptr[e];
                    if (v > min_v) {
                        uint32_t pos = K - 1;
                        while (pos > 0 && (v > tv[pos - 1] || (v == tv[pos - 1] && e < ti[pos - 1]))) {
                            tv[pos] = tv[pos - 1];
                            ti[pos] = ti[pos - 1];
                            --pos;
                        }
                        tv[pos] = v;
                        ti[pos] = e;
                        min_v = tv[K - 1];
                    }
                }
                for (uint32_t k = 0; k < K; ++k) {
                    id_out[k] = ti[k];
                    w_out[k] = probs_ptr[ti[k]];
                }
            } else {
                std::iota(order.begin(), order.end(), 0u);
                std::partial_sort(order.begin(), order.begin() + K, order.end(),
                                  [&](uint32_t a, uint32_t b) {
                                      if (sel_ptr[a] != sel_ptr[b]) return sel_ptr[a] > sel_ptr[b];
                                      return a < b;
                                  });
                for (uint32_t k = 0; k < K; ++k) {
                    id_out[k] = order[k];
                    w_out[k] = probs_ptr[order[k]];
                }
            }

            if (params.gating_func == MoeGatingFunc::SoftmaxWeight) {
                float max_v = w_out[0];
                for (uint32_t k = 1; k < K; ++k) {
                    if (w_out[k] > max_v) max_v = w_out[k];
                }
                double sum = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    float v = std::exp(w_out[k] - max_v);
                    w_out[k] = v;
                    sum += static_cast<double>(v);
                }
                float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                for (uint32_t k = 0; k < K; ++k) w_out[k] *= inv;
            }

            normalize_row(w_out, K, params);
            if (down_exps_scale != nullptr) {
                for (uint32_t k = 0; k < K; ++k) {
                    w_out[k] *= down_exps_scale[id_out[k]];
                    if (!std::isfinite(w_out[k])) throw std::domain_error("moe_route_tokens: invalid scaled weight");
                }
            }
        }
    };

    if (M >= 64u) {
        get_moe_4core_pool().parallel_for(M, 32u, [&](size_t b, size_t e) {
            process_range(static_cast<uint32_t>(b), static_cast<uint32_t>(e));
        }, get_moe_route_workers());
    } else {
        process_range(0u, M);
    }

    bucket_selected_experts(res, E, cap_tm);
    return res;
}

// ============================================================================
// 4-Core Router Linear + Optional FP32 Softmax / Sigmoid Gating
// ============================================================================

uint32_t emit_moe_router_4core(MultiCoreCmdBuffer& cmd_buf, const MoeRouterConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || cfg.n_experts == 0 || (cfg.hidden_size % 16u) != 0) {
        throw std::invalid_argument("MoeRouterConfig: M>0, n_experts>0, hidden_size multiple of 16 required");
    }
    if (cfg.weight_is_quantized && (!cfg.group_size || (cfg.hidden_size % cfg.group_size) != 0)) {
        throw std::invalid_argument("MoeRouterConfig: quantized router requires hidden_size % group_size == 0");
    }

    const uint32_t M = cfg.M;
    const uint32_t K = cfg.hidden_size;
    const uint32_t E = cfg.n_experts;
    const bool do_softmax = cfg.apply_gating_on_npu && (cfg.gating_func == MoeGatingFunc::Softmax);
    const bool do_sigmoid = cfg.apply_gating_on_npu && (cfg.gating_func == MoeGatingFunc::Sigmoid);
    if (cfg.select_k && (M <= 1 || (!do_softmax && !do_sigmoid) || cfg.select_k > 16 ||
                         E < 2 * cfg.select_k + 1 || E > 65535 || cfg.offset_iota_u32 % 4)) {
        throw std::invalid_argument("MoeRouterConfig: unsupported selected output");
    }
    const uint32_t p0_k = cfg.weight_is_quantized ? plane0_k_bytes(K, cfg.weight_bits) : (K * 2u);
    const uint32_t p1_k = cfg.weight_is_quantized ? plane1_k_bytes(K, cfg.weight_bits) : 0u;
    const bool needs_u8q = cfg.weight_is_quantized &&
                           (p1_k > 0u || is_mxfp4_weight(cfg.weight_bits, cfg.sym_zp_bf16));
    const uint32_t ng_total = cfg.weight_is_quantized ? (K / cfg.group_size) : 0u;
    const uint64_t p1_off = cfg.offset_weight + static_cast<uint64_t>(E) * p0_k;

    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t peak_lmem = 0;

    // Case 1: M == 1 (Decode) -> partition E across active cores!
    // Uses sMM2_NT(tn, K, 1, W_bf, X_bf, yt_f32, Fp32) -> direct contiguous L2S [1, tn] F32!
    if (M == 1u) {
        uint32_t e_start[kCoreNum] = {0}, e_len[kCoreNum] = {0};
        partition_cores(E, num_cores, e_start, e_len, /*prefer_multiple_16=*/true);
        const uint32_t max_e = *std::max_element(e_len, e_len + num_cores);

        // Choose tk & tn that fit easily in 256 KiB/lane; prefer >=2 N-tiles/core for ping-pong overlap!
        uint32_t tk = K;
        while (tk > 2048u && (tk % 2u) == 0) tk /= 2u;
        const uint32_t sp_align =
            (cfg.weight_is_quantized && (cfg.weight_bits == 5u || cfg.weight_bits == 6u))
                ? ((cfg.weight_bits == 5u)
                       ? (((K % 256u) == 0) ? 256u : (((K % 128u) == 0) ? 128u : 32u))
                       : 128u)
                : 0u;
        if (sp_align > 0u) {
            tk = std::max(sp_align, (tk / sp_align) * sp_align);
        }
        uint32_t tn = (tk == K && max_e >= 64u) ? 32u : std::min<uint32_t>(max_e, 64u);
        auto calc_dec_lmem = [&](uint32_t t_n, uint32_t t_k) {
            uint32_t cur = 0;
            cur += lmem_bytes(1u, t_k, TiuPrec::Bf16); // x
            uint32_t w_b = cfg.weight_is_quantized
                               ? lmem_bytes(t_n, plane0_k_bytes(t_k, cfg.weight_bits), TiuPrec::Int8)
                               : lmem_bytes(t_n, t_k, TiuPrec::Bf16);
            cur += 2u * w_b;
            if (p1_k > 0) {
                cur += 2u * lmem_bytes(t_n, plane1_k_bytes(t_k, cfg.weight_bits), TiuPrec::Int8);
            }
            if (needs_u8q) {
                cur += lmem_bytes(t_n, t_k, TiuPrec::Int8);
            }
            if (cfg.weight_is_quantized) {
                cur += 2u * align64(div_up(t_n, kNpuNum) * (t_k / cfg.group_size) * 4u);
                cur += lmem_bytes(t_n, t_k, TiuPrec::Bf16); // dq
            }
            cur += 2u * lmem_bytes(t_n, 1u, TiuPrec::Fp32); // yt_acc[2]
            if (cfg.has_router_bias) cur += 2u * lmem_bytes(t_n, 1u, TiuPrec::Fp32); // b_lmem[2]
            if (t_k < K) cur += lmem_bytes(t_n, 1u, TiuPrec::Fp32); // yt_part
            if (do_sigmoid) cur += 4u * lmem_bytes(t_n, 1u, TiuPrec::Fp32);
            return cur;
        };
        while (calc_dec_lmem(tn, tk) > kLaneSize && tn > 16u) tn /= 2u;
        const uint32_t min_tk = (sp_align > 0u) ? sp_align : 256u;
        while (calc_dec_lmem(tn, tk) > kLaneSize && tk > min_tk) {
            if (sp_align > 0u) {
                tk = std::max(min_tk, ((tk / 2u) / sp_align) * sp_align);
            } else {
                tk /= 2u;
            }
        }
        if (calc_dec_lmem(tn, tk) > kLaneSize) {
            throw std::runtime_error("emit_moe_router_4core(M=1): LMEM overflow");
        }

        uint32_t cur = 0;
        const uint32_t x_lmem = cur; cur += lmem_bytes(1u, tk, TiuPrec::Bf16);
        const uint32_t w_one = cfg.weight_is_quantized
                                   ? lmem_bytes(tn, plane0_k_bytes(tk, cfg.weight_bits), TiuPrec::Int8)
                                   : lmem_bytes(tn, tk, TiuPrec::Bf16);
        const uint32_t w_lmem[2] = {cur, cur + w_one}; cur += 2u * w_one;
        uint32_t whi_lmem[2] = {0, 0}, u8q_lmem = 0, q_lmem[2] = {0, 0}, dq_lmem = 0;
        if (p1_k > 0) {
            uint32_t hi_one = lmem_bytes(tn, plane1_k_bytes(tk, cfg.weight_bits), TiuPrec::Int8);
            whi_lmem[0] = cur; cur += hi_one;
            whi_lmem[1] = cur; cur += hi_one;
        }
        if (needs_u8q) {
            u8q_lmem = cur; cur += lmem_bytes(tn, tk, TiuPrec::Int8);
        }
        if (cfg.weight_is_quantized) {
            uint32_t q_one = align64(div_up(tn, kNpuNum) * (tk / cfg.group_size) * 4u);
            q_lmem[0] = cur; cur += q_one;
            q_lmem[1] = cur; cur += q_one;
            dq_lmem = cur; cur += lmem_bytes(tn, tk, TiuPrec::Bf16);
        }
        const uint32_t yt_one = lmem_bytes(tn, 1u, TiuPrec::Fp32);
        const uint32_t yt_acc[2] = {cur, cur + yt_one}; cur += 2u * yt_one;
        uint32_t rb_lmem[2] = {0, 0};
        if (cfg.has_router_bias) {
            rb_lmem[0] = cur; cur += yt_one;
            rb_lmem[1] = cur; cur += yt_one;
        }
        const uint32_t yt_part = (tk < K) ? cur : 0u;
        if (tk < K) cur += lmem_bytes(tn, 1u, TiuPrec::Fp32);
        uint32_t sig_t[4] = {0, 0, 0, 0};
        if (do_sigmoid) {
            uint32_t cs = lmem_bytes(tn, 1u, TiuPrec::Fp32);
            for (int i = 0; i < 4; ++i) { sig_t[i] = cur; cur += cs; }
        }
        peak_lmem = cur;

        for (uint32_t c = 0; c < num_cores; ++c) {
            CoreCmdStream& st = cmd_buf.core(c);
            const uint32_t n_base = e_start[c];
            const uint32_t n_len = e_len[c];
            if (n_len == 0) continue;

            if (tk == K) {
                // Single-K fast path: load X once + double-buffered ping-pong over N-tiles!
                const uint32_t num_tiles = div_up(n_len, tn);
                st.emit_dma_tensor(
                    make_s2l_2d(1u, K, K, DmaFormat::Bf16, cfg.tag_input, cfg.offset_input, x_lmem),
                    PatchRole::Input, PatchRole::None, cfg.patch_slot_id);

                auto load_rt_tile = [&](uint32_t t_idx) {
                    const uint32_t ln = t_idx * tn;
                    const uint32_t cur_tn = std::min(tn, n_len - ln);
                    const uint32_t n_abs = n_base + ln;
                    const uint32_t buf = t_idx & 1u;
                    if (cfg.weight_is_quantized) {
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_tn, p0_k, p0_k, DmaFormat::Int8,
                                        cfg.tag_weight,
                                        cfg.offset_weight + static_cast<uint64_t>(n_abs) * p0_k,
                                        w_lmem[buf]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        if (p1_k > 0) {
                            st.emit_dma_tensor(
                                make_s2l_2d(cur_tn, p1_k, p1_k, DmaFormat::Int8,
                                            cfg.tag_weight,
                                            p1_off + static_cast<uint64_t>(n_abs) * p1_k,
                                            whi_lmem[buf]),
                                PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        }
                        st.emit_dma_tensor(
                            make_s2l_scale_zp(cur_tn, ng_total, ng_total,
                                              cfg.tag_scale_zp, cfg.offset_scale_zp,
                                              n_abs, 0u, q_lmem[buf], cfg.sym_zp_bf16),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                    } else {
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_tn, K, K, DmaFormat::Bf16,
                                        cfg.tag_weight,
                                        cfg.offset_weight + static_cast<uint64_t>(n_abs) * K * 2ULL,
                                        w_lmem[buf]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                    }
                    if (cfg.has_router_bias) {
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_tn, 1u, 1u, DmaFormat::Fp32,
                                        cfg.tag_bias,
                                        cfg.offset_router_bias + static_cast<uint64_t>(n_abs) * 4ULL,
                                        rb_lmem[buf]),
                            PatchRole::Bias, PatchRole::None, cfg.patch_slot_id);
                    }
                };
                auto store_rt_tile = [&](uint32_t t_idx) {
                    const uint32_t ln = t_idx * tn;
                    const uint32_t cur_tn = std::min(tn, n_len - ln);
                    const uint32_t n_abs = n_base + ln;
                    const uint32_t buf = t_idx & 1u;
                    st.emit_dma_tensor(
                        make_l2s_2d(cur_tn, 1u, 1u, DmaFormat::Fp32, yt_acc[buf],
                                    cfg.tag_output, cfg.offset_output + static_cast<uint64_t>(n_abs) * 4ULL),
                        PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
                };

                load_rt_tile(0u);
                for (uint32_t t = 0; t < num_tiles; ++t) {
                    const uint32_t ln = t * tn;
                    const uint32_t cur_tn = std::min(tn, n_len - ln);
                    const uint32_t buf = t & 1u;
                    st.parallel_begin();
                    if (t + 1u < num_tiles) load_rt_tile(t + 1u);
                    if (t > 0u) store_rt_tile(t - 1u);
                    uint32_t w_use = w_lmem[buf];
                    if (cfg.weight_is_quantized) {
                        emit_dequant_weight_tile_lmem(st, cur_tn, K, cfg.group_size,
                                                      cfg.weight_bits, false,
                                                      w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_lmem,
                                                      cfg.sym_zp_bf16);
                        w_use = dq_lmem;
                    }
                    st.emit_mm2(make_mm2_nt(cur_tn, K, 1u, w_use, x_lmem, yt_acc[buf], false, TiuPrec::Fp32));
                    if (cfg.has_router_bias) {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_tn, 1u, yt_acc[buf], yt_acc[buf], rb_lmem[buf]);
                    }
                    if (do_sigmoid) {
                        emit_lmem_fp32_sigmoid(st, cur_tn, 1u, yt_acc[buf], yt_acc[buf],
                                               sig_t[0], sig_t[1], sig_t[2], sig_t[3]);
                    }
                    st.parallel_end();
                }
                store_rt_tile(num_tiles - 1u);
                continue;
            }

            for (uint32_t local_n = 0; local_n < n_len; local_n += tn) {
                const uint32_t cur_tn = std::min(tn, n_len - local_n);
                const uint32_t n_abs = n_base + local_n;

                for (uint32_t k_off = 0; k_off < K; k_off += tk) {
                    const uint32_t cur_tk = std::min(tk, K - k_off);
                    const bool is_first_k = (k_off == 0);
                    st.emit_dma_tensor(
                        make_s2l_2d(1u, cur_tk, K, DmaFormat::Bf16,
                                    cfg.tag_input, cfg.offset_input + static_cast<uint64_t>(k_off) * 2ULL,
                                    x_lmem),
                        PatchRole::Input, PatchRole::None, cfg.patch_slot_id);

                    uint32_t w_use = w_lmem[0];
                    if (cfg.weight_is_quantized) {
                        uint32_t k_p0 = plane0_k_bytes(cur_tk, cfg.weight_bits);
                        uint32_t k_p0_off = plane0_k_bytes(k_off, cfg.weight_bits);
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_tn, k_p0, p0_k, DmaFormat::Int8,
                                        cfg.tag_weight,
                                        cfg.offset_weight + static_cast<uint64_t>(n_abs) * p0_k + k_p0_off,
                                        w_lmem[0]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        if (p1_k > 0) {
                            uint32_t k_p1 = plane1_k_bytes(cur_tk, cfg.weight_bits);
                            uint32_t k_p1_off = plane1_k_bytes(k_off, cfg.weight_bits);
                            st.emit_dma_tensor(
                                make_s2l_2d(cur_tn, k_p1, p1_k, DmaFormat::Int8,
                                            cfg.tag_weight,
                                            p1_off + static_cast<uint64_t>(n_abs) * p1_k + k_p1_off,
                                            whi_lmem[0]),
                                PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        }
                        st.emit_dma_tensor(
                            make_s2l_scale_zp(cur_tn, cur_tk / cfg.group_size, ng_total,
                                              cfg.tag_scale_zp, cfg.offset_scale_zp,
                                              n_abs, k_off / cfg.group_size, q_lmem[0],
                                              cfg.sym_zp_bf16),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                        emit_dequant_weight_tile_lmem(st, cur_tn, cur_tk, cfg.group_size,
                                                      cfg.weight_bits, false,
                                                      w_lmem[0], whi_lmem[0], u8q_lmem, q_lmem[0], dq_lmem,
                                                      cfg.sym_zp_bf16, false, K);
                        w_use = dq_lmem;
                    } else {
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_tn, cur_tk, K, DmaFormat::Bf16,
                                        cfg.tag_weight,
                                        cfg.offset_weight + (static_cast<uint64_t>(n_abs) * K + k_off) * 2ULL,
                                        w_lmem[0]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                    }

                    if (is_first_k) {
                        st.emit_mm2(make_mm2_nt(cur_tn, cur_tk, 1u, w_use, x_lmem, yt_acc[0], false, TiuPrec::Fp32));
                    } else {
                        st.emit_mm2(make_mm2_nt(cur_tn, cur_tk, 1u, w_use, x_lmem, yt_part, false, TiuPrec::Fp32));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_tn, 1u, yt_acc[0], yt_acc[0], yt_part);
                    }
                }

                if (cfg.has_router_bias) {
                    st.emit_dma_tensor(
                        make_s2l_2d(cur_tn, 1u, 1u, DmaFormat::Fp32,
                                    cfg.tag_bias,
                                    cfg.offset_router_bias + static_cast<uint64_t>(n_abs) * 4ULL,
                                    rb_lmem[0]),
                        PatchRole::Bias, PatchRole::None, cfg.patch_slot_id);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_tn, 1u, yt_acc[0], yt_acc[0], rb_lmem[0]);
                }
                if (do_sigmoid) {
                    emit_lmem_fp32_sigmoid(st, cur_tn, 1u, yt_acc[0], yt_acc[0],
                                           sig_t[0], sig_t[1], sig_t[2], sig_t[3]);
                }

                // Direct contiguous L2S from [1, cur_tn, 1, 1] F32 -> DDR [cur_tn] F32!
                st.emit_dma_tensor(
                    make_l2s_2d(cur_tn, 1u, 1u, DmaFormat::Fp32, yt_acc[0],
                                cfg.tag_output, cfg.offset_output + static_cast<uint64_t>(n_abs) * 4ULL),
                    PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
            }
        }

        if (do_softmax) {
            // Barrier so all 4 cores finish writing raw FP32 logits, then Core 0 runs FP32 Softmax!
            uint16_t mid_msg = static_cast<uint16_t>(0x18 + ((cfg.barrier_msg_id - 0x18 + 63) & 0x3F));
            cmd_buf.emit_all_cores_barrier(mid_msg);

            CoreCmdStream& st0 = cmd_buf.core(0);
            uint32_t sc = 0;
            uint32_t x_sm = sc; sc += lmem_bytes(1u, E, TiuPrec::Fp32);
            uint32_t o_sm = sc; sc += lmem_bytes(1u, E, TiuPrec::Fp32);
            uint32_t r_sm = sc; sc += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            uint32_t t0_sm = sc; sc += lmem_bytes(1u, E, TiuPrec::Fp32);
            uint32_t t1_sm = sc; sc += lmem_bytes(1u, E, TiuPrec::Fp32);
            uint32_t t2_sm = sc; sc += lmem_bytes(1u, E, TiuPrec::Fp32);
            peak_lmem = std::max(peak_lmem, sc);
            if (sc > kLaneSize) {
                throw std::runtime_error("emit_moe_router_4core: E too large for LMEM Softmax");
            }

            st0.emit_dma_tensor(
                make_s2l_2d(1u, E, E, DmaFormat::Fp32, cfg.tag_output, cfg.offset_output, x_sm));
            emit_lmem_fp32_softmax(st0, 1u, E, x_sm, o_sm, r_sm, t0_sm, t1_sm, t2_sm);
            st0.emit_dma_tensor(
                make_l2s_2d(1u, E, E, DmaFormat::Fp32, o_sm, cfg.tag_output, cfg.offset_output));
        }

        if (cfg.emit_end_barrier) {
            cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
        }
        return peak_lmem;
    }

    // Case 2: M > 1 (Prefill) -> partition M across active cores so Softmax/Sigmoid fuse in LMEM with ZERO barrier!
    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_cores(M, num_cores, m_start, m_len, /*prefer_multiple_16=*/false);
    const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    uint32_t tk = K;
    while (tk > 2048u && (tk % 2u) == 0) tk /= 2u;
    if (cfg.weight_is_quantized && (cfg.weight_bits == 5u || cfg.weight_bits == 6u)) {
        const uint32_t sp_align = (cfg.weight_bits == 5u)
                                      ? (((K % 256u) == 0) ? 256u : (((K % 128u) == 0) ? 128u : 32u))
                                      : 128u;
        tk = std::max(sp_align, (tk / sp_align) * sp_align);
    }

    uint32_t chosen_tm = 0, chosen_tn = 0;
    auto calc_pre_lmem = [&](uint32_t tm, uint32_t tn, uint32_t t_k) -> uint32_t {
        uint32_t cur = 0;
        cur += lmem_bytes(tm, t_k, TiuPrec::Bf16); // x
        uint32_t w_b = cfg.weight_is_quantized
                           ? lmem_bytes(tn, plane0_k_bytes(t_k, cfg.weight_bits), TiuPrec::Int8)
                           : lmem_bytes(tn, t_k, TiuPrec::Bf16);
        cur += w_b;
        if (p1_k > 0) {
            cur += lmem_bytes(tn, plane1_k_bytes(t_k, cfg.weight_bits), TiuPrec::Int8);
        }
        if (needs_u8q) {
            cur += lmem_bytes(tn, t_k, TiuPrec::Int8);
        }
        if (cfg.weight_is_quantized) {
            cur += align64(div_up(tn, kNpuNum) * (t_k / cfg.group_size) * 4u);
            cur += lmem_bytes(tn, t_k, TiuPrec::Bf16);
        }
        cur += lmem_bytes(tm, E, TiuPrec::Fp32); // y_all [tm, E] F32 (contiguous across E!)
        cur += lmem_bytes(tm, tn, TiuPrec::Fp32); // y_tile [tm, tn] F32
        if (cfg.has_router_bias) {
            cur += lmem_bytes(1u, E, TiuPrec::Fp32);
            cur += lmem_bytes(kNpuNum, E, TiuPrec::Fp32);
        }
        if (do_softmax || do_sigmoid) {
            // Aliases W/dq after MatMul finishes, or reserve explicitly
            uint32_t gate_b = 4u * lmem_bytes(tm, E, TiuPrec::Fp32) + lmem_bytes(tm, 1u, TiuPrec::Fp32);
            cur += gate_b;
        }
        return cur;
    };

    for (uint32_t cand_tm : {64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
        uint32_t tm = std::min(max_m, cand_tm);
        if (tm == 0) continue;
        for (uint32_t cand_tn : {64u, 32u, 16u, 8u}) {
            uint32_t tn = std::min(E, cand_tn);
            if (tn == 0) continue;
            if (calc_pre_lmem(tm, tn, tk) <= kLaneSize) {
                chosen_tm = tm;
                chosen_tn = tn;
                break;
            }
        }
        if (chosen_tm > 0) break;
    }
    if (chosen_tm == 0) {
        throw std::runtime_error("emit_moe_router_4core(M>1): failed to find LMEM tiling");
    }

    uint32_t cur = 0;
    const uint32_t x_lmem = cur; cur += lmem_bytes(chosen_tm, tk, TiuPrec::Bf16);
    const uint32_t w_lmem = cur;
    cur += cfg.weight_is_quantized
               ? lmem_bytes(chosen_tn, plane0_k_bytes(tk, cfg.weight_bits), TiuPrec::Int8)
               : lmem_bytes(chosen_tn, tk, TiuPrec::Bf16);
    uint32_t whi_lmem = 0, u8q_lmem = 0, q_lmem = 0, dq_lmem = 0;
    if (p1_k > 0) {
        whi_lmem = cur; cur += lmem_bytes(chosen_tn, plane1_k_bytes(tk, cfg.weight_bits), TiuPrec::Int8);
    }
    if (needs_u8q) {
        u8q_lmem = cur; cur += lmem_bytes(chosen_tn, tk, TiuPrec::Int8);
    }
    if (cfg.weight_is_quantized) {
        q_lmem = cur; cur += align64(div_up(chosen_tn, kNpuNum) * (tk / cfg.group_size) * 4u);
        dq_lmem = cur; cur += lmem_bytes(chosen_tn, tk, TiuPrec::Bf16);
    }
    const uint32_t y_all_lmem = cur; cur += lmem_bytes(chosen_tm, E, TiuPrec::Fp32);
    const uint32_t y_tile_lmem = cur; cur += lmem_bytes(chosen_tm, chosen_tn, TiuPrec::Fp32);
    uint32_t rb_row_lmem = 0, rb_bc_lmem = 0;
    if (cfg.has_router_bias) {
        rb_row_lmem = cur; cur += lmem_bytes(1u, E, TiuPrec::Fp32);
        rb_bc_lmem = cur;  cur += lmem_bytes(kNpuNum, E, TiuPrec::Fp32);
    }
    uint32_t g_red = 0, g_t0 = 0, g_t1 = 0, g_t2 = 0, g_out = 0;
    if (do_softmax || do_sigmoid) {
        g_red = cur; cur += lmem_bytes(chosen_tm, 1u, TiuPrec::Fp32);
        g_t0 = cur;  cur += lmem_bytes(chosen_tm, E, TiuPrec::Fp32);
        g_t1 = cur;  cur += lmem_bytes(chosen_tm, E, TiuPrec::Fp32);
        g_t2 = cur;  cur += lmem_bytes(chosen_tm, E, TiuPrec::Fp32);
        g_out = cur; cur += lmem_bytes(chosen_tm, E, TiuPrec::Fp32);
    }
    peak_lmem = cur;

    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);
        const uint32_t m_base = m_start[c];
        const uint32_t m_cnt = m_len[c];
        if (m_cnt == 0) continue;

        if (cfg.has_router_bias) {
            st.emit_dma_tensor(
                make_s2l_2d(1u, E, E, DmaFormat::Fp32, cfg.tag_bias, cfg.offset_router_bias, rb_row_lmem),
                PatchRole::Bias, PatchRole::None, cfg.patch_slot_id);
            emit_lane_bcast_f32(st, E, rb_bc_lmem, rb_row_lmem);
        }

        for (uint32_t lm = 0; lm < m_cnt; lm += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, m_cnt - lm);
            const uint32_t m_abs = m_base + lm;
            const uint32_t e_eu = f32_eu_stride(E);

            // Hoist X[tm, K] load outside e_off loop when tk == K (eliminates 4x redundant DDR reads!)
            if (tk == K) {
                st.emit_dma_tensor(
                    make_s2l_2d(tm, K, K, DmaFormat::Bf16,
                                cfg.tag_input,
                                cfg.offset_input + static_cast<uint64_t>(m_abs) * K * 2ULL,
                                x_lmem),
                    PatchRole::Input, PatchRole::None, cfg.patch_slot_id);
            }
            // Compute y_all[tm, E] F32 tile-by-tile along E (copying each tile into y_all slice!)
            for (uint32_t e_off = 0; e_off < E; e_off += chosen_tn) {
                const uint32_t cur_tn = std::min(chosen_tn, E - e_off);
                for (uint32_t k_off = 0; k_off < K; k_off += tk) {
                    const uint32_t cur_tk = std::min(tk, K - k_off);
                    const bool is_first_k = (k_off == 0);
                    if (tk < K) {
                        st.emit_dma_tensor(
                            make_s2l_2d(tm, cur_tk, K, DmaFormat::Bf16,
                                        cfg.tag_input,
                                        cfg.offset_input + (static_cast<uint64_t>(m_abs) * K + k_off) * 2ULL,
                                        x_lmem),
                            PatchRole::Input, PatchRole::None, cfg.patch_slot_id);
                    }

                    uint32_t w_use = w_lmem;
                    if (cfg.weight_is_quantized) {
                        uint32_t k_p0 = plane0_k_bytes(cur_tk, cfg.weight_bits);
                        uint32_t k_p0_off = plane0_k_bytes(k_off, cfg.weight_bits);
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_tn, k_p0, p0_k, DmaFormat::Int8,
                                        cfg.tag_weight,
                                        cfg.offset_weight + static_cast<uint64_t>(e_off) * p0_k + k_p0_off,
                                        w_lmem),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        if (p1_k > 0) {
                            uint32_t k_p1 = plane1_k_bytes(cur_tk, cfg.weight_bits);
                            uint32_t k_p1_off = plane1_k_bytes(k_off, cfg.weight_bits);
                            st.emit_dma_tensor(
                                make_s2l_2d(cur_tn, k_p1, p1_k, DmaFormat::Int8,
                                            cfg.tag_weight,
                                            p1_off + static_cast<uint64_t>(e_off) * p1_k + k_p1_off,
                                            whi_lmem),
                                PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        }
                        st.emit_dma_tensor(
                            make_s2l_scale_zp(cur_tn, cur_tk / cfg.group_size, ng_total,
                                              cfg.tag_scale_zp, cfg.offset_scale_zp,
                                              e_off, k_off / cfg.group_size, q_lmem,
                                              cfg.sym_zp_bf16),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                        emit_dequant_weight_tile_lmem(st, cur_tn, cur_tk, cfg.group_size,
                                                      cfg.weight_bits, false,
                                                      w_lmem, whi_lmem, u8q_lmem, q_lmem, dq_lmem,
                                                      cfg.sym_zp_bf16, false, K);
                        w_use = dq_lmem;
                    } else {
                        st.emit_dma_tensor(
                            make_s2l_2d(cur_tn, cur_tk, K, DmaFormat::Bf16,
                                        cfg.tag_weight,
                                        cfg.offset_weight + (static_cast<uint64_t>(e_off) * K + k_off) * 2ULL,
                                        w_lmem),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                    }

                    // Write directly into y_tile_lmem [tm, cur_tn] F32, then copy/accum into y_all[tm, e_off..]!
                    st.emit_mm2(make_mm2_nt(tm, cur_tk, cur_tn, x_lmem, w_use, y_tile_lmem, false, TiuPrec::Fp32));
                    const uint32_t dst_slice_addr = y_all_lmem + e_off * 4u;
                    const uint32_t tile_eu = f32_eu_stride(cur_tn);
                    if (is_first_k) {
                        ArDesc cp;
                        cp.tsk_eu_typ = ArEuType::Copy;
                        cp.tsk_opd_num = 1;
                        cp.opt_res0_prec = TiuPrec::Fp32;
                        cp.opt_opd0_prec = TiuPrec::Fp32;
                        cp.short_res0_str = ShortStride::UserStride;
                        cp.short_opd0_str = ShortStride::UserStride;
                        cp.res0_c = static_cast<uint16_t>(tm);
                        cp.res0_w = static_cast<uint16_t>(cur_tn);
                        cp.res0_addr = dst_slice_addr;
                        cp.opd0_addr = y_tile_lmem;
                        cp.res0_c_str = e_eu;
                        cp.res0_w_str = 1;
                        cp.opd0_c_str = tile_eu;
                        cp.opd0_w_str = 1;
                        st.emit_ar(cp);
                    } else {
                        ArDesc ad;
                        ad.tsk_eu_typ = ArEuType::Add;
                        ad.tsk_opd_num = 2;
                        ad.opt_res0_prec = TiuPrec::Fp32;
                        ad.opt_opd0_prec = TiuPrec::Fp32;
                        ad.opt_opd1_prec = TiuPrec::Fp32;
                        ad.short_res0_str = ShortStride::UserStride;
                        ad.short_opd0_str = ShortStride::UserStride;
                        ad.short_opd1_str = ShortStride::UserStride;
                        ad.res0_c = static_cast<uint16_t>(tm);
                        ad.res0_w = static_cast<uint16_t>(cur_tn);
                        ad.res0_addr = dst_slice_addr;
                        ad.opd0_addr = dst_slice_addr;
                        ad.opd1_addr = y_tile_lmem;
                        ad.res0_c_str = e_eu;
                        ad.res0_w_str = 1;
                        ad.opd0_c_str = e_eu;
                        ad.opd0_w_str = 1;
                        ad.opd1_c_str = tile_eu;
                        ad.opd1_w_str = 1;
                        st.emit_ar(ad);
                    }
                }
            }

            if (cfg.has_router_bias) {
                ArDesc ad;
                ad.tsk_eu_typ = ArEuType::Add;
                ad.tsk_opd_num = 2;
                ad.opt_res0_prec = TiuPrec::Fp32;
                ad.opt_opd0_prec = TiuPrec::Fp32;
                ad.opt_opd1_prec = TiuPrec::Fp32;
                ad.short_opd1_str = ShortStride::UserStride;
                ad.res0_c = static_cast<uint16_t>(tm);
                ad.res0_w = static_cast<uint16_t>(E);
                ad.res0_addr = y_all_lmem;
                ad.opd0_addr = y_all_lmem;
                ad.opd1_addr = rb_bc_lmem;
                ad.opd1_n_str = 0;
                ad.opd1_c_str = 0;
                ad.opd1_h_str = 0;
                ad.opd1_w_str = 1;
                st.emit_ar(ad);
            }

            uint32_t out_src = y_all_lmem;
            if (do_softmax) {
                emit_lmem_fp32_softmax(st, tm, E, y_all_lmem, g_out, g_red, g_t0, g_t1, g_t2);
                out_src = g_out;
            } else if (do_sigmoid) {
                emit_lmem_fp32_sigmoid(st, tm, E, y_all_lmem, g_out, g_t0, g_t1, g_t2, g_out);
                out_src = g_out;
            }

            if (cfg.select_k) {
                if ((2 * cfg.select_k + 1) * kEuBytes > g_t0)
                    throw std::invalid_argument("MoeRouterConfig: insufficient top-k scratch");
                // sCMP scalar broadcast is lane-local. Starting a fresh group
                // prevents row 16 from comparing against row 0's maximum.
                for (uint32_t start = 0; start < tm; start += kNpuNum) {
                    const uint32_t src = out_src + (start / kNpuNum) * e_eu * sizeof(float);
                    emit_selected_rows(st, cfg, std::min(tm-start, kNpuNum), m_abs + start,
                                       src, g_t0, g_t1, g_t2, x_lmem);
                }
                continue;
            }
            st.emit_dma_tensor(
                make_l2s_2d(tm, E, E, DmaFormat::Fp32, out_src,
                            cfg.tag_output,
                            cfg.offset_output + static_cast<uint64_t>(m_abs) * E * 4ULL),
                PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// Expert-Major N-Sliced 3D MoE Weight Layout Planner (GDMA_gather ready)
// ============================================================================

bool plan_moe_sliced_weight_layout(uint32_t N, uint32_t K, uint32_t E,
                                   uint32_t weight_bits, uint32_t group_size,
                                   uint16_t sym_zp_bf16,
                                   MoeSlicedWeightLayout& out,
                                   bool lane_major,
                                   uint32_t slice_mult) {
    out = MoeSlicedWeightLayout{};
    if (E <= 1u || E > 65535u || N == 0 || K == 0 ||
        (weight_bits != 4 && weight_bits != 5 && weight_bits != 6 && weight_bits != 8) ||
        (group_size != 32 && group_size != 64 && group_size != 128 && group_size != 256 &&
         !is_nvfp4_weight(weight_bits, sym_zp_bf16, group_size)) ||
        (weight_bits == 6 && (K % 128u || sym_zp_bf16)) ||
        (weight_bits == 5 && (K % 32u)) ||
        (K % group_size) != 0) {
        return false;
    }
    if ((N % (kCoreNum * kNpuNum)) != 0) {
        return false;
    }
    const uint32_t p0_kb = plane0_k_bytes(K, weight_bits);
    const uint32_t p1_kb = plane1_k_bytes(K, weight_bits);
    const uint32_t ng = K / group_size;
    if ((p0_kb % 4u) != 0 || (p1_kb % 4u) != 0) {
        return false;
    }

    const uint32_t total_n_blocks = N / kNpuNum; // Multiple of kCoreNum (4)
    const uint32_t step = (slice_mult >= kCoreNum && (slice_mult % kCoreNum) == 0 &&
                           (total_n_blocks % slice_mult) == 0)
                              ? slice_mult
                              : kCoreNum;
    uint32_t chosen_slices = 0;
    for (uint32_t ns = step; ns <= total_n_blocks; ns += step) {
        if ((total_n_blocks % ns) != 0) continue;
        const uint32_t sn = N / ns;
        if (static_cast<uint64_t>(sn) * (p0_kb / 4u) > 65535ULL) continue;
        if (p1_kb > 0 && static_cast<uint64_t>(sn) * (p1_kb / 4u) > 65535ULL) continue;
        if (static_cast<uint64_t>(sn) * ng > 65535ULL) continue;
        chosen_slices = ns;
        break;
    }
    if (chosen_slices == 0) return false;

    const uint32_t sn = N / chosen_slices;
    const uint32_t q_eb = (sym_zp_bf16 != 0) ? 2u : 4u;
    out.n_slices = chosen_slices;
    out.slice_n = sn;
    out.n_experts = E;
    out.p0_kb = p0_kb;
    out.p1_kb = p1_kb;
    out.ng = ng;
    out.q_elem_bytes = q_eb;

    uint64_t cur = 0;
    out.w0_base = cur;
    out.w0_exp_stride = static_cast<uint64_t>(sn) * p0_kb;
    out.w0_slice_stride = align_up_sz(static_cast<size_t>(E) * out.w0_exp_stride, 256u);
    cur = align_up_sz(cur + static_cast<uint64_t>(chosen_slices) * out.w0_slice_stride, 256u);

    if (p1_kb > 0) {
        out.w1_base = cur;
        out.w1_exp_stride = static_cast<uint64_t>(sn) * p1_kb;
        out.w1_slice_stride = align_up_sz(static_cast<size_t>(E) * out.w1_exp_stride, 256u);
        cur = align_up_sz(cur + static_cast<uint64_t>(chosen_slices) * out.w1_slice_stride, 256u);
    }

    out.q_base = cur;
    out.q_exp_stride = static_cast<uint64_t>(sn) * ng * q_eb;
    out.q_slice_stride = align_up_sz(static_cast<size_t>(E) * out.q_exp_stride, 256u);
    cur = align_up_sz(cur + static_cast<uint64_t>(chosen_slices) * out.q_slice_stride, 4096u);
    out.total_bytes = cur;
    out.lane_major = lane_major && K <= 2048u && sn > kNpuNum && (sn % kNpuNum) == 0 &&
                     (p0_kb % kEuBytes) == 0;
    return true;
}

// ============================================================================
// On-Chip 1/2/4-Core Router + Gating + Iterative Exact Top-K + Weight Renorm (M = 1)
// ============================================================================

// Inputs are the descending top K of a softmax without selection bias.
// FastTwoSum accumulates the dropped mantissas. Split products make the
// reciprocal residual available even when the rounded product is exactly 1.
static uint32_t compensated_inverse(CoreCmdStream& st, uint32_t k, uint32_t terms, uint32_t base) {
    constexpr uint32_t w = 1, stride = kEuBytes;
    constexpr auto f = TiuPrec::Fp32;
    auto tmp = [&](int i) { return base + i * stride; };
    auto add = [&](unsigned d, unsigned a, unsigned b) { emit_ar_bin(st, ArEuType::Add, f, 1, w, d, a, b); };
    auto sub = [&](unsigned d, unsigned a, unsigned b) { emit_ar_bin(st, ArEuType::Sub, f, 1, w, d, a, b); };
    auto mul = [&](unsigned d, unsigned a, unsigned b) { emit_ar_bin(st, ArEuType::Mul, f, 1, w, d, a, b); };
    auto scaled = [&](unsigned d, unsigned a, float c) { emit_ar_const(st, ArEuType::Mul, f, 1, w, d, a, f32_bits(c)); };
    uint32_t s = terms;
    const auto lo = tmp(2), e = tmp(3);
    sub(lo, s, s);
    for (uint32_t i = 1; i < k; ++i) {
        const auto b = terms + i * stride, t = tmp(i & 1);
        add(t, s, b);
        sub(e, t, s);
        sub(e, b, e);
        add(lo, lo, e);
        s = t;
    }
    const auto z = tmp(4), v = tmp(5), p = tmp(6), u = tmp(7);
    SfuDesc rs;
    rs.tsk_eu_typ = SfuEuType::Rsqrt;
    rs.opt_res0_prec = f;
    rs.opt_opd0_prec = f;
    rs.opd2_n_str = 3;
    rs.res0_n = 1; rs.res0_c = 1; rs.res0_h = 1; rs.res0_w = static_cast<uint16_t>(w);
    rs.res0_addr = z;
    rs.opd0_addr = s;
    st.emit_sfu(rs);
    mul(v, z, z);
    auto split = [&](unsigned hi, unsigned low, unsigned a) {
        scaled(e, a, 4097.0f);
        sub(z, e, a);
        sub(hi, e, z);
        sub(low, a, hi);
    };
    const auto sh = tmp(8), sl = tmp(9), vh = tmp(10), vl = tmp(11);
    split(sh, sl, s);
    split(vh, vl, v);
    mul(p, s, v);
    mul(z, sh, vh);
    sub(e, p, z);
    mul(z, sl, vh);
    sub(e, e, z);
    mul(z, sh, vl);
    sub(e, e, z);
    mul(z, sl, vl);
    sub(e, e, z); // p - s*v
    emit_ar_const(st, ArEuType::Sub, f, 1, w, u, p, f32_bits(1.0f));
    sub(e, e, u);
    mul(z, lo, v);
    sub(e, e, z);
    mul(z, e, v);
    add(v, v, z);
    return v;
}

uint32_t emit_moe_router_topk_4core(MultiCoreCmdBuffer& cmd_buf,
                                    const MoeRouterTopKConfig& cfg,
                                    uint16_t& msg) {
    if (!cfg.index_scale || (cfg.index_scale & (cfg.index_scale - 1u)) ||
        cfg.n_experts > UINT16_MAX / cfg.index_scale ||
        (cfg.compensated_norm && (cfg.has_exp_probs_bias || cfg.gating_func != MoeGatingFunc::Softmax ||
                                  cfg.norm_eps != 0.0f || cfg.clamp_min * cfg.n_experts > 0.5f)) ||
        cfg.M == 0 || cfg.M > 8 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 ||
        cfg.n_experts == 0 || cfg.n_experts > 65535u || cfg.top_k == 0 || cfg.top_k > cfg.n_experts ||
        !std::isfinite(cfg.norm_eps) || !std::isfinite(cfg.clamp_min) || !std::isfinite(cfg.weights_scale)) {
        throw std::invalid_argument("MoeRouterTopKConfig: invalid dimensions");
    }

    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    // 1. 1/2/4-core Router MatMul -> offset_router_scores (optionally 2-chip or 4-chip C2C sharded!)
    const uint32_t shard_rank = cfg.router_shard_rank & 0xFFu;
    const bool shard_cascade = (cfg.router_shard_rank & kRouterShardCascadeFlag) != 0u;
    const bool sharded_nchip = ((cfg.router_shard_count == 2u || cfg.router_shard_count == 4u) &&
                                shard_rank < cfg.router_shard_count &&
                                cfg.router_c2c_seq != nullptr && cfg.M == 1u &&
                                !cfg.weight_is_quantized &&
                                (cfg.n_experts % cfg.router_shard_count) == 0 &&
                                cmd_buf.num_cores() == kCoreNum && cmd_buf.core_start() == 0u);
    MoeRouterConfig rc;
    rc.M = cfg.M;
    rc.hidden_size = cfg.hidden_size;
    rc.n_experts = sharded_nchip ? (cfg.n_experts / cfg.router_shard_count) : cfg.n_experts;
    rc.weight_is_quantized = cfg.weight_is_quantized;
    rc.weight_bits = cfg.weight_bits;
    rc.group_size = cfg.group_size;
    rc.sym_zp_bf16 = cfg.sym_zp_bf16;
    // Keep raw scores for the post-sync finite check, even for sigmoid.
    rc.apply_gating_on_npu = false;
    rc.gating_func = cfg.gating_func;
    rc.tag_input = cfg.tag_input;
    rc.offset_input = cfg.offset_input;
    rc.tag_weight = cfg.tag_weight;
    rc.offset_weight = sharded_nchip
                           ? (cfg.offset_weight + static_cast<uint64_t>(shard_rank) *
                                                      rc.n_experts * cfg.hidden_size * sizeof(uint16_t))
                           : cfg.offset_weight;
    rc.tag_scale_zp = cfg.tag_scale_zp;
    rc.offset_scale_zp = cfg.offset_scale_zp;
    rc.tag_output = cfg.tag_scratch;
    rc.offset_output = sharded_nchip
                           ? (cfg.offset_router_scores + static_cast<uint64_t>(shard_rank) *
                                                             rc.n_experts * sizeof(float))
                           : cfg.offset_router_scores;
    rc.has_router_bias = cfg.has_router_bias;
    rc.tag_bias = cfg.tag_aux;
    rc.offset_router_bias = sharded_nchip
                                ? (cfg.offset_router_bias + static_cast<uint64_t>(shard_rank) *
                                                                rc.n_experts * sizeof(float))
                                : cfg.offset_router_bias;
    rc.emit_end_barrier = true;
    rc.barrier_msg_id = next_msg();
    uint32_t peak_lmem = emit_moe_router_4core(cmd_buf, rc);
    if (sharded_nchip) {
        const C2cTopologyKind topo = (cfg.router_shard_count == 2u)
                                         ? C2cTopologyKind::DualDirect
                                         : (shard_cascade ? C2cTopologyKind::QuadCascade
                                                          : C2cTopologyKind::QuadSwitch);
        emit_c2c_allgather_f32_nchip(cmd_buf, cfg.router_shard_count, shard_rank, topo,
                                     cfg.tag_scratch, cfg.offset_router_scores, rc.n_experts,
                                     msg, *cfg.router_c2c_seq, /*skip_start_barrier=*/true);
    }

    // 2. Per row: Optional Softmax + Optional exp_probs_bias + Iterative Exact Top-K + Renorm -> DDR!
    const uint32_t E = cfg.n_experts;
    const uint32_t K = cfg.top_k;


    uint32_t sc = 0;
    const uint32_t probs_lmem = sc;   sc += lmem_bytes(1u, E, TiuPrec::Fp32);
    const uint32_t iota_lmem = sc;    sc += lmem_bytes(1u, E, TiuPrec::Int32);
    const uint32_t cand_lmem = sc;    sc += lmem_bytes(1u, E, TiuPrec::Int32);
    const uint32_t sel_lmem = cfg.has_exp_probs_bias ? sc : probs_lmem;
    if (cfg.has_exp_probs_bias) sc += lmem_bytes(1u, E, TiuPrec::Fp32);
    const uint32_t idx_out_lmem = sc; sc += align64(K * kEuBytes);
    const uint32_t w_out_lmem = sc;   sc += align64(K * kEuBytes);
    const uint32_t w_vec_lmem = sc;   sc += lmem_bytes(1u, K, TiuPrec::Fp32);
    const uint32_t w_eu_lmem = sc;    sc += align64(K * kEuBytes);
    const uint32_t red_lmem = sc;     sc += lmem_bytes(1u, 1u, TiuPrec::Fp32);
    const uint32_t t0_lmem = sc;      sc += lmem_bytes(1u, std::max(E, K), TiuPrec::Fp32);
    const uint32_t t1_lmem = sc;      sc += lmem_bytes(1u, std::max(E, K), TiuPrec::Fp32);
    const uint32_t t2_lmem = sc;      sc += lmem_bytes(1u, std::max(E, K), TiuPrec::Fp32);
    const uint32_t comp_lmem = sc;
    if (cfg.compensated_norm) sc += 12 * kEuBytes;
    peak_lmem = std::max(peak_lmem, sc);
    if (sc > kLaneSize) {
        throw std::runtime_error("emit_moe_router_topk_4core: E too large for LMEM Top-K");
    }

    // Keep the same scalar reduction order for each row, regardless of batch
    // width. Independent rows can run in parallel after the GEMM barrier.
    for (uint32_t row = 0; row < cfg.M; ++row) {
        auto& st0 = cmd_buf.core(row % cmd_buf.num_cores());
        const uint64_t slot_offset = static_cast<uint64_t>(row) * K * kEuBytes;
        // Load router scores [1, E] F32 + iota [1, E] U32 (+ optional exp_probs_bias [1, E] F32)
        st0.emit_dma_tensor(
            make_s2l_2d(1u, E, E, DmaFormat::Fp32, cfg.tag_scratch, cfg.offset_router_scores + row * E * 4ULL, probs_lmem));
        st0.emit_dma_tensor(
            make_s2l_2d(1u, E, E, DmaFormat::Int32, cfg.tag_aux, cfg.offset_iota_u32, iota_lmem));

        if (cfg.gating_func == MoeGatingFunc::Softmax) {
            emit_lmem_fp32_softmax(st0, 1u, E, probs_lmem, probs_lmem, red_lmem, t0_lmem, t1_lmem, t2_lmem);
        } else if (cfg.gating_func == MoeGatingFunc::Sigmoid) {
            emit_lmem_fp32_sigmoid(st0, 1u, E, probs_lmem, probs_lmem, t0_lmem, t1_lmem, t2_lmem, cand_lmem);
        }

        if (cfg.has_exp_probs_bias) {
            st0.emit_dma_tensor(
                make_s2l_2d(1u, E, E, DmaFormat::Fp32, cfg.tag_aux, cfg.offset_exp_probs_bias, t0_lmem));
            emit_ar_bin(st0, ArEuType::Add, TiuPrec::Fp32, 1u, E, sel_lmem, probs_lmem, t0_lmem);
        }

        // Iterative Top-K with ascending-index tie breaking for equal device scores.
        const uint32_t neg_max_bits = f32_bits(-3.4e38f);
        for (uint32_t r = 0; r < K; ++r) {
            const uint32_t cur_idx = idx_out_lmem + r * kEuBytes;
            const uint32_t cur_val = w_out_lmem + r * kEuBytes;
            const uint32_t max_dst = cfg.has_exp_probs_bias ? red_lmem : cur_val;

            // 2a. max_v = ReduceMax(sel[1, E])
            emit_reduce_w(st0, ReduceEuType::Max, TiuPrec::Fp32, 1u, E, max_dst, sel_lmem);

            // 2b. cand[i] = (sel[i] == max_v) ? iota[i] : E-1
            {
                CmpDesc c1;
                c1.tsk_eu_typ = CmpEuType::Se;
                c1.opt_opd0_prec = TiuPrec::Fp32; c1.opt_opd0_sign = 1;
                c1.opt_opd2_prec = TiuPrec::Int32; c1.opt_opd2_sign = 1;
                c1.opt_opd3_const = 1;
                c1.short_opd0_str = ShortStride::AlignEu;
                c1.short_opd1_str = ShortStride::UserStride; // opd1_*_str=0 broadcasts scalar max_dst!
                c1.res0_n = 1; c1.res0_c = 1; c1.res0_h = 1; c1.res0_w = static_cast<uint16_t>(E);
                c1.res0_addr = cand_lmem;
                c1.opd0_addr = sel_lmem;
                c1.opd1_addr = max_dst;
                c1.opd2_addr = iota_lmem;
                // E-1 is also the largest valid index. This preserves the minimum
                // on ties and bounds GDMA even when NaN has no equality match.
                c1.opd3_addr = E - 1u;
                st0.emit_cmp(c1);
            }

            // 2c. best_idx = ReduceMin(cand[1, E]) -> guaranteed lowest index on exact tie!
            emit_reduce_w(st0, ReduceEuType::Min, TiuPrec::Int32, 1u, E, cur_idx, cand_lmem);

            // 2d. When exp_probs_bias is used, extract unbiased probs[best_idx] via sCMP + ReduceSum!
            if (cfg.has_exp_probs_bias) {
                CmpDesc cp;
                cp.tsk_eu_typ = CmpEuType::Se;
                cp.opt_opd0_prec = TiuPrec::Int32; cp.opt_opd0_sign = 1;
                cp.opt_opd2_prec = TiuPrec::Fp32;  cp.opt_opd2_sign = 1;
                cp.opt_opd3_const = 1;
                cp.short_opd0_str = ShortStride::AlignEu;
                cp.short_opd1_str = ShortStride::UserStride;
                cp.res0_n = 1; cp.res0_c = 1; cp.res0_h = 1; cp.res0_w = static_cast<uint16_t>(E);
                cp.res0_addr = t0_lmem;
                cp.opd0_addr = iota_lmem;
                cp.opd1_addr = cur_idx;
                cp.opd2_addr = probs_lmem;
                cp.opd3_addr = 0u; // 0.0f
                st0.emit_cmp(cp);
                emit_reduce_w(st0, ReduceEuType::Sum, TiuPrec::Fp32, 1u, E, cur_val, t0_lmem);
            }

            // 2e. Mask out selected index: sel[i] = (iota[i] == best_idx) ? -3.4e38f : sel[i]
            if (r + 1u < K) {
                CmpDesc c2;
                c2.tsk_eu_typ = CmpEuType::Se;
                c2.opt_opd0_prec = TiuPrec::Int32; c2.opt_opd0_sign = 1;
                c2.opt_opd2_prec = TiuPrec::Fp32;  c2.opt_opd2_sign = 1;
                c2.opt_opd2_const = 1;
                c2.short_opd0_str = ShortStride::AlignEu;
                c2.short_opd1_str = ShortStride::UserStride;
                c2.res0_n = 1; c2.res0_c = 1; c2.res0_h = 1; c2.res0_w = static_cast<uint16_t>(E);
                c2.res0_addr = sel_lmem;
                c2.opd0_addr = iota_lmem;
                c2.opd1_addr = cur_idx;
                c2.opd2_addr = neg_max_bits;
                c2.opd3_addr = sel_lmem;
                st0.emit_cmp(c2);
            }
        }

        // 3. Pack K scalar weights (stride 8 F32 = 32B) -> contiguous w_vec[1, K]
        {
            ArDesc pk;
            pk.tsk_eu_typ = ArEuType::Copy;
            pk.tsk_opd_num = 1;
            pk.opt_res0_prec = TiuPrec::Fp32;
            pk.opt_opd0_prec = TiuPrec::Fp32;
            pk.short_res0_str = ShortStride::UserStride;
            pk.short_opd0_str = ShortStride::UserStride;
            pk.res0_n = 1; pk.res0_c = 1; pk.res0_h = static_cast<uint16_t>(K); pk.res0_w = 1;
            pk.res0_addr = w_vec_lmem;
            pk.opd0_addr = w_out_lmem;
            pk.res0_h_str = 1; pk.res0_w_str = 1;
            pk.opd0_h_str = 8; pk.opd0_w_str = 1;
            st0.emit_ar(pk);
        }

        // 4. Optional SoftmaxWeight / Weight Normalization / Scaling (matches moe_route_tokens!)
        if (cfg.gating_func == MoeGatingFunc::SoftmaxWeight) {
            emit_lmem_fp32_softmax(st0, 1u, K, w_vec_lmem, w_vec_lmem, red_lmem, t0_lmem, t1_lmem, t2_lmem);
        }
        if (cfg.normalize_weights && cfg.compensated_norm) {
            // At least one softmax probability is >= 1/E. The checked
            // clamp cannot bind on this bias-free, descending top-K path.
            const auto inv = compensated_inverse(st0, K, w_out_lmem, comp_lmem);
            emit_ar_bcast_w(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, K, w_vec_lmem, w_vec_lmem, inv);
        } else if (cfg.normalize_weights) {
            emit_reduce_w(st0, ReduceEuType::Sum, TiuPrec::Fp32, 1u, K, red_lmem, w_vec_lmem);
            if (cfg.norm_eps > 0.0f) {
                emit_ar_const(st0, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, red_lmem, red_lmem, f32_bits(cfg.norm_eps));
            } else {
                emit_ar_const(st0, ArEuType::Max, TiuPrec::Fp32, 1u, 1u, red_lmem, red_lmem, f32_bits(cfg.clamp_min));
            }
            // Full 24-bit IEEE FP32 reciprocal via sSFU Rsqrt (opd2_n_str=3) + square + 1 Newton-Raphson step!
            // (Hardware sAR Div is ~9-bit approx with ~2e-3 error; Rsqrt^2 + NR matches CPU fdiv to <= 1 ULP!)
            {
                SfuDesc rs;
                rs.tsk_eu_typ = SfuEuType::Rsqrt;
                rs.opt_res0_prec = TiuPrec::Fp32;
                rs.opt_opd0_prec = TiuPrec::Fp32;
                rs.opd2_n_str = 3; // 4 Newton-Raphson iterations -> full FP32 precision
                rs.res0_n = 1; rs.res0_c = 1; rs.res0_h = 1; rs.res0_w = 1;
                rs.res0_addr = t0_lmem;
                rs.opd0_addr = red_lmem;
                st0.emit_sfu(rs);
            }
            emit_ar_bin(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, t1_lmem, t0_lmem, t0_lmem);       // inv0 = r^2
            for (int nr = 0; nr < 2; ++nr) {
                emit_ar_bin(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, t2_lmem, red_lmem, t1_lmem);      // sum * inv
                emit_ar_const(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, t2_lmem, t2_lmem, f32_bits(-1.0f));
                emit_ar_const(st0, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, t2_lmem, t2_lmem, f32_bits(2.0f)); // 2 - sum*inv
                emit_ar_bin(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, t1_lmem, t1_lmem, t2_lmem);       // inv *= (2 - sum*inv)
            }
            emit_ar_bcast_w(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, K, w_vec_lmem, w_vec_lmem, t1_lmem);
        }
        if (cfg.weights_scale != 0.0f && cfg.weights_scale != 1.0f) {
            emit_ar_const(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, K, w_vec_lmem, w_vec_lmem, f32_bits(cfg.weights_scale));
        }

        // 4b. Optional per-expert down_exps_scale[e] multiplied into normalized routing weights
        if (cfg.has_down_exps_scale) {
            st0.emit_dma_tensor(
                make_s2l_2d(1u, E, E, DmaFormat::Fp32, cfg.tag_aux, cfg.offset_down_exps_scale, probs_lmem));
            for (uint32_t r = 0; r < K; ++r) {
                const uint32_t cur_idx = idx_out_lmem + r * kEuBytes;
                const uint32_t cur_sc = w_out_lmem + r * kEuBytes;
                CmpDesc cp;
                cp.tsk_eu_typ = CmpEuType::Se;
                cp.opt_opd0_prec = TiuPrec::Int32; cp.opt_opd0_sign = 1;
                cp.opt_opd2_prec = TiuPrec::Fp32;  cp.opt_opd2_sign = 1;
                cp.opt_opd3_const = 1;
                cp.short_opd0_str = ShortStride::AlignEu;
                cp.short_opd1_str = ShortStride::UserStride;
                cp.res0_n = 1; cp.res0_c = 1; cp.res0_h = 1; cp.res0_w = static_cast<uint16_t>(E);
                cp.res0_addr = t0_lmem;
                cp.opd0_addr = iota_lmem;
                cp.opd1_addr = cur_idx;
                cp.opd2_addr = probs_lmem;
                cp.opd3_addr = 0u;
                st0.emit_cmp(cp);
                emit_reduce_w(st0, ReduceEuType::Sum, TiuPrec::Fp32, 1u, E, cur_sc, t0_lmem);
            }
            {
                ArDesc pk;
                pk.tsk_eu_typ = ArEuType::Copy;
                pk.tsk_opd_num = 1;
                pk.opt_res0_prec = TiuPrec::Fp32;
                pk.opt_opd0_prec = TiuPrec::Fp32;
                pk.short_res0_str = ShortStride::UserStride;
                pk.short_opd0_str = ShortStride::UserStride;
                pk.res0_n = 1; pk.res0_c = 1; pk.res0_h = static_cast<uint16_t>(K); pk.res0_w = 1;
                pk.res0_addr = t0_lmem;
                pk.opd0_addr = w_out_lmem;
                pk.res0_h_str = 1; pk.res0_w_str = 1;
                pk.opd0_h_str = 8; pk.opd0_w_str = 1;
                st0.emit_ar(pk);
            }
            emit_ar_bin(st0, ArEuType::Mul, TiuPrec::Fp32, 1u, K, w_vec_lmem, w_vec_lmem, t0_lmem);
        }

        // 5. Expand w_vec[K] -> EU-replicated w_eu_lmem[K, 8] F32 (so Phase 2 LBc broadcasts all K slots in 1 op!)
        {
            ArDesc ex;
            ex.tsk_eu_typ = ArEuType::Copy;
            ex.tsk_opd_num = 1;
            ex.opt_res0_prec = TiuPrec::Fp32;
            ex.opt_opd0_prec = TiuPrec::Fp32;
            ex.short_res0_str = ShortStride::UserStride;
            ex.short_opd0_str = ShortStride::UserStride;
            ex.res0_n = 1; ex.res0_c = 1; ex.res0_h = static_cast<uint16_t>(K); ex.res0_w = 8;
            ex.res0_addr = w_eu_lmem;
            ex.opd0_addr = w_vec_lmem;
            ex.res0_h_str = 8; ex.res0_w_str = 1;
            ex.opd0_h_str = 1; ex.opd0_w_str = 0;
            st0.emit_ar(ex);
        }

        // Selection and tie breaking use original IDs. Only address
        // generation uses the scaled row indices.
        for (uint32_t scale = cfg.index_scale; scale > 1u; scale >>= 1u) {
            emit_ar_bin(st0, ArEuType::Add, TiuPrec::Int32, 1u, K * 8u,
                        idx_out_lmem, idx_out_lmem, idx_out_lmem);
        }

        // 6. Store top_idx_eu [K * 8] U32 and top_w_eu [K * 8] F32 to DDR scratch
        st0.emit_dma_tensor(
            make_l2s_2d(1u, K * 8u, K * 8u, DmaFormat::Int32, idx_out_lmem,
                        cfg.tag_scratch, cfg.offset_top_idx_eu + slot_offset));
        st0.emit_dma_tensor(
            make_l2s_2d(1u, K * 8u, K * 8u, DmaFormat::Fp32, w_eu_lmem,
                        cfg.tag_scratch, cfg.offset_top_w_eu + slot_offset));
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}


// ============================================================================
// 4-Core Shared Expert Scalar Gate: sigmoid(X @ w_gate) -> [M] FP32
// ============================================================================

uint32_t emit_moe_shared_gate_4core(MultiCoreCmdBuffer& cmd_buf, const MoeSharedGateConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0) {
        throw std::invalid_argument("MoeSharedGateConfig: M>0 and hidden_size multiple of 16 required");
    }
    const uint32_t M = cfg.M;
    const uint32_t K = cfg.hidden_size;
    const uint32_t tk = std::min<uint32_t>(K, 2048u);

    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_cores(M, num_cores, m_start, m_len, /*prefer_multiple_16=*/false);
    const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);
    const uint32_t tm_cap = std::min<uint32_t>(max_m, 64u);

    uint32_t cur = 0;
    const uint32_t w0_lmem = cur;  cur += lmem_bytes(1u, tk, TiuPrec::Fp32);
    const uint32_t wbc_lmem = cur; cur += lmem_bytes(kNpuNum, tk, TiuPrec::Fp32);
    const uint32_t xbf_lmem = cur; cur += lmem_bytes(tm_cap, tk, TiuPrec::Bf16);
    const uint32_t xf_lmem = cur;  cur += lmem_bytes(tm_cap, tk, TiuPrec::Fp32);
    const uint32_t acc_lmem = cur; cur += lmem_bytes(tm_cap, 1u, TiuPrec::Fp32);
    const uint32_t part_lmem = cur;cur += lmem_bytes(tm_cap, 1u, TiuPrec::Fp32);
    const uint32_t t0_lmem = cur;  cur += lmem_bytes(tm_cap, 1u, TiuPrec::Fp32);
    const uint32_t t1_lmem = cur;  cur += lmem_bytes(tm_cap, 1u, TiuPrec::Fp32);
    const uint32_t t2_lmem = cur;  cur += lmem_bytes(tm_cap, 1u, TiuPrec::Fp32);
    const uint32_t t3_lmem = cur;  cur += lmem_bytes(tm_cap, 1u, TiuPrec::Fp32);
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_moe_shared_gate_4core: LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);
        const uint32_t m_base = m_start[c];
        const uint32_t m_cnt = m_len[c];
        if (m_cnt == 0) continue;

        for (uint32_t lm = 0; lm < m_cnt; lm += tm_cap) {
            const uint32_t tm = std::min(tm_cap, m_cnt - lm);
            const uint32_t m_abs = m_base + lm;

            for (uint32_t k_off = 0; k_off < K; k_off += tk) {
                const uint32_t cur_tk = std::min(tk, K - k_off);
                st.emit_dma_tensor(
                    make_s2l_2d(1u, cur_tk, K, cfg.weight_bf16 ? DmaFormat::Bf16 : DmaFormat::Fp32,
                                cfg.tag_weight, cfg.offset_weight + uint64_t(k_off) * (cfg.weight_bf16 ? 2u : 4u),
                                cfg.weight_bf16 ? xbf_lmem : w0_lmem),
                    PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                if (cfg.weight_bf16) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, cur_tk, w0_lmem, xbf_lmem);
                }
                emit_lane_bcast_f32(st, cur_tk, wbc_lmem, w0_lmem);
                st.emit_dma_tensor(
                    make_s2l_2d(tm, cur_tk, K, DmaFormat::Bf16,
                                cfg.tag_input,
                                cfg.offset_input + (static_cast<uint64_t>(m_abs) * K + k_off) * 2ULL,
                                xbf_lmem));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, cur_tk, xf_lmem, xbf_lmem);
                emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, cur_tk, xf_lmem, xf_lmem, wbc_lmem);
                if (k_off == 0) {
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, cur_tk, acc_lmem, xf_lmem);
                } else {
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, cur_tk, part_lmem, xf_lmem);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, acc_lmem, acc_lmem, part_lmem);
                }
            }
            emit_lmem_fp32_sigmoid(st, tm, 1u, acc_lmem, acc_lmem, t0_lmem, t1_lmem, t2_lmem, t3_lmem);
            st.emit_dma_tensor(
                make_l2s_2d(tm, 1u, 1u, DmaFormat::Fp32, acc_lmem,
                            cfg.tag_output, cfg.offset_output + static_cast<uint64_t>(m_abs) * 4ULL));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// 4-Core Sparse MoE FFN Decode (M = 1):
//   Mode 0 (ZeroBubble): Cross-expert flattened continuous ping-pong queue for
//     Phase 1 (X loaded once, zero inter-expert bubbles) & Phase 2 (1-DMA EU-aligned
//     routing_w, 1-DMA packed x_swiglu, direct FP32 sMM2_NT, 16-lane transposed FP32
//     accum, unlocked tn up to max_phase2_tn, zero inter-expert bubbles).
//   Mode 1 (ExpertParallel): Each core owns k/4 complete routed experts — SwiGLU
//     output [1, ffn_exp] stays in LMEM feeding directly into DownProj (ZERO DDR
//     intermediate & ZERO mid-barrier for routed experts), then 1 barrier + 4-core
//     lightweight partial reduction + optional Shared Expert DownProj.
//   Mode 2 (Legacy): Original per-expert Phase 1 / Phase 2 baseline for ablation.
// ============================================================================

namespace {

// Load an exact scalar-gate weight tile. The FP32 input scratch
// is free until the normalized activation is widened immediately after it.
void load_shared_gate_weight(CoreCmdStream& st, uint32_t tk, uint32_t hidden, uint32_t k_off,
                             uint8_t tag, uint64_t offset, bool bf16, uint32_t tmp, uint32_t dst) {
    st.emit_dma_tensor(make_s2l_2d(1u, tk, hidden, bf16 ? DmaFormat::Bf16 : DmaFormat::Fp32,
                                   tag, offset + uint64_t(k_off) * (bf16 ? 2u : 4u), bf16 ? tmp : dst));
    if (bf16) emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, tk, dst, tmp);
}

// Helper: emit inline shared-expert scalar gate sigmoid(norm_x . w_gate_inp) -> dst_scalar_lmem (lane 0 F32)
void emit_inline_shexp_gate_m1(CoreCmdStream& st,
                               uint32_t hidden_size,
                               uint8_t tag_act, uint64_t off_norm_x,
                               uint8_t tag_w, uint64_t off_gate_inp, bool bf16,
                               uint32_t sg_tk,
                               uint32_t sg_xbf, uint32_t sg_xf, uint32_t sg_wf,
                               uint32_t dst_scalar, uint32_t sg_part,
                               uint32_t sg_t0, uint32_t sg_t1, uint32_t sg_t2, uint32_t sg_t3) {
    for (uint32_t k_off = 0; k_off < hidden_size; k_off += sg_tk) {
        const uint32_t cur_tk = std::min(sg_tk, hidden_size - k_off);
        st.emit_dma_tensor(
            make_s2l_2d(1u, cur_tk, hidden_size, DmaFormat::Bf16,
                        tag_act, off_norm_x + static_cast<uint64_t>(k_off) * 2ULL,
                        sg_xbf));
        load_shared_gate_weight(st, cur_tk, hidden_size, k_off, tag_w, off_gate_inp, bf16, sg_xf, sg_wf);
        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, cur_tk, sg_xf, sg_xbf);
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, cur_tk, sg_xf, sg_xf, sg_wf);
        if (k_off == 0) {
            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, cur_tk, dst_scalar, sg_xf);
        } else {
            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, cur_tk, sg_part, sg_xf);
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, dst_scalar, dst_scalar, sg_part);
        }
    }
    emit_lmem_fp32_sigmoid(st, 1u, 1u, dst_scalar, dst_scalar, sg_t0, sg_t1, sg_t2, sg_t3);
}

// Helper: 64-lane in-LMEM FP32 GLU (SwiGLU / GeGLU / GeGLU-ERF) on transposed [tn, tm] BF16 -> [tm, tn] BF16 via 1 WcTs
inline uint32_t glu_transposed_slabs(GluAct act) {
    return (act == GluAct::GeluErf) ? 7u : 6u;
}

void emit_lmem_swiglu_transposed(CoreCmdStream& st,
                                 uint32_t tn, uint32_t tm,
                                 uint32_t gate_bf, uint32_t up_bf,
                                 uint32_t sw_scratch_base, uint32_t sw_f32_stride,
                                 uint32_t y_out_bf,
                                 GluAct act = GluAct::Silu,
                                 float glu_alpha = 1.702f,
                                 float glu_limit = 7.0f,
                                 uint32_t g_bias_f32 = 0,
                                 uint32_t u_bias_f32 = 0) {
    const uint32_t gate_f = sw_scratch_base;
    const uint32_t up_f = gate_f + sw_f32_stride;
    const uint32_t tmp0 = up_f + sw_f32_stride;
    const uint32_t tmp1 = tmp0 + sw_f32_stride;
    const uint32_t tmp2 = tmp1 + sw_f32_stride;
    const uint32_t sig_f = tmp2 + sw_f32_stride;

    auto add_col_bias = [&](uint32_t dst_f, uint32_t bias_a) {
        if (!bias_a) return;
        if (tm == 1u) {
            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tn, 1u, dst_f, dst_f, bias_a);
        } else {
            emit_ar_bcast_w(st, ArEuType::Add, TiuPrec::Fp32, tn, tm, dst_f, dst_f, bias_a);
        }
    };

    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tn, tm, gate_f, gate_bf);
    add_col_bias(gate_f, g_bias_f32);
    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tn, tm, up_f, up_bf);
    add_col_bias(up_f, u_bias_f32);
    if (act == GluAct::GeluTanh) {
        emit_lmem_fp32_gelu_tanh(st, tn, tm, gate_f, sig_f, tmp0, tmp1, tmp2, sig_f);
        detail::multiply_to_bf16(st, tn, tm, gate_bf, sig_f, up_f);
    } else if (act == GluAct::GeluErf) {
        const uint32_t tmp4 = sig_f + sw_f32_stride;
        emit_lmem_fp32_gelu_erf(st, tn, tm, gate_f, gate_f, tmp0, tmp1, tmp2, sig_f, tmp4);
        detail::multiply_to_bf16(st, tn, tm, gate_bf, gate_f, up_f);
    } else if (act == GluAct::SwigluOai) {
        emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tn, tm, gate_f, gate_f, f32_bits(glu_limit));
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tn, tm, sig_f, gate_f, f32_bits(glu_alpha));
        emit_lmem_fp32_sigmoid(st, tn, tm, sig_f, sig_f, tmp0, tmp1, tmp2, sig_f);
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tn, tm, gate_f, gate_f, sig_f);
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
        cl.res0_c = static_cast<uint16_t>(tn);
        cl.res0_w = static_cast<uint16_t>(tm);
        cl.res0_addr = up_f;
        cl.opd0_addr = up_f;
        cl.opd1_addr = f32_bits(-glu_limit);
        cl.opd2_addr = f32_bits(glu_limit);
        st.emit_ar(cl);
        emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tn, tm, up_f, up_f, f32_bits(1.0f));
        detail::multiply_to_bf16(st, tn, tm, gate_bf, gate_f, up_f);
    } else {
        emit_lmem_fp32_sigmoid(st, tn, tm, gate_f, sig_f, tmp0, tmp1, tmp2, sig_f);
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tn, tm, gate_f, gate_f, sig_f);
        detail::multiply_to_bf16(st, tn, tm, gate_bf, gate_f, up_f);
    }
    st.emit_cw_bc(make_wc_ts_2d(tm, tn, gate_bf, y_out_bf));
}

uint32_t emit_moe_ffn_decode_zerobubble_4core(MultiCoreCmdBuffer& cmd_buf,
                                              const MoeFfnDecodeConfig& cfg,
                                              std::function<uint16_t()>& next_msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t ng_h = H / cfg.group_size;
    const uint64_t out_ddr_off = (cfg.offset_out == UINT64_MAX) ? cfg.offset_hidden : cfg.offset_out;
    uint32_t peak_lmem = 0;

    // ------------------------------------------------------------------------
    // Phase 1: Flattened Cross-Expert Zero-Bubble FusedSwiGLU Queue!
    //   X[1, H] loaded ONCE per core; continuous ping-pong across ALL (k + shared) experts!
    // ------------------------------------------------------------------------
    {
        uint32_t exp_n_start[kCoreNum] = {0}, exp_n_len[kCoreNum] = {0};
        partition_cores(cfg.ffn_exp_size, num_cores, exp_n_start, exp_n_len, /*prefer_multiple_16=*/true);
        uint32_t sh_n_start[kCoreNum] = {0}, sh_n_len[kCoreNum] = {0};
        if (cfg.has_shared_expert) {
            partition_cores(cfg.ffn_shexp_size, num_cores, sh_n_start, sh_n_len, /*prefer_multiple_16=*/true);
        }
        const uint32_t max_core_n = std::max(
            *std::max_element(exp_n_len, exp_n_len + num_cores),
            cfg.has_shared_expert ? *std::max_element(sh_n_len, sh_n_len + num_cores) : 0u);

        uint32_t max_p0 = std::max(plane0_k_bytes(H, cfg.gate_bits), plane0_k_bytes(H, cfg.up_bits));
        uint32_t max_p1 = std::max(plane1_k_bytes(H, cfg.gate_bits), plane1_k_bytes(H, cfg.up_bits));
        if (cfg.has_shared_expert) {
            max_p0 = std::max(max_p0, std::max(plane0_k_bytes(H, cfg.shexp_gate_bits),
                                               plane0_k_bytes(H, cfg.shexp_up_bits)));
            max_p1 = std::max(max_p1, std::max(plane1_k_bytes(H, cfg.shexp_gate_bits),
                                               plane1_k_bytes(H, cfg.shexp_up_bits)));
        }
        const bool any_split = (max_p1 > 0);
        const bool any_u8q = any_split ||
                             is_mxfp4_weight(cfg.gate_bits, cfg.gate_sym_zp) ||
                             is_mxfp4_weight(cfg.up_bits, cfg.up_sym_zp) ||
                             (cfg.has_shared_expert &&
                              (is_mxfp4_weight(cfg.shexp_gate_bits, cfg.shexp_gate_sym_zp) ||
                               is_mxfp4_weight(cfg.shexp_up_bits, cfg.shexp_up_sym_zp)));

        const uint32_t sw_slabs = glu_transposed_slabs(cfg.glu_act);
        auto calc_p1_lmem = [&](uint32_t tn) -> uint32_t {
            uint32_t cur = 0;
            cur += lmem_bytes(1u, H, TiuPrec::Bf16);                   // x_addr
            cur += 2u * lmem_bytes(tn, max_p0, TiuPrec::Int8);         // w[2]
            if (any_split) {
                cur += 2u * lmem_bytes(tn, max_p1, TiuPrec::Int8);     // whi[2]
            }
            if (any_u8q) {
                cur += lmem_bytes(tn, H, TiuPrec::Int8);               // u8q
            }
            cur += 2u * align64(div_up(tn, kNpuNum) * ng_h * 4u);      // q[2]
            uint32_t dq_b = lmem_bytes(tn, H, TiuPrec::Bf16);
            uint32_t sw_one = align64(div_up(tn, kNpuNum) * kEuBytes);
            cur += std::max(dq_b, sw_slabs * sw_one);                  // dq / glu scratch
            cur += 2u * align64(div_up(tn, kNpuNum) * kEuBytes);       // gate_bf, up_bf
            cur += 2u * align64(bf16_eu_stride(tn) * 2u);              // y_out[2]
            return cur;
        };

        uint32_t chosen_tn = 0;
        for (uint32_t cand : {256u, 192u, 160u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            uint32_t tn = std::min(cand, max_core_n);
            if (tn == 0 || (tn % kNpuNum) != 0) continue;
            if ((max_core_n % tn) == 0 && calc_p1_lmem(tn) <= kLaneSize) {
                chosen_tn = tn;
                break;
            }
        }
        if (chosen_tn == 0) {
            for (uint32_t cand : {256u, 192u, 160u, 128u, 96u, 64u, 48u, 32u, 16u}) {
                uint32_t tn = std::min(cand, max_core_n);
                if (tn == 0 || (tn % kNpuNum) != 0) continue;
                if (calc_p1_lmem(tn) <= kLaneSize) {
                    chosen_tn = tn;
                    break;
                }
            }
        }
        if (chosen_tn == 0) {
            throw std::runtime_error("emit_moe_ffn_decode_zerobubble_4core: Phase 1 LMEM overflow");
        }

        uint32_t cur = 0;
        const uint32_t x_addr = cur; cur += lmem_bytes(1u, H, TiuPrec::Bf16);
        const uint32_t w_one = lmem_bytes(chosen_tn, max_p0, TiuPrec::Int8);
        const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
        uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
        if (any_split) {
            uint32_t hi_one = lmem_bytes(chosen_tn, max_p1, TiuPrec::Int8);
            whi_addr[0] = cur; cur += hi_one;
            whi_addr[1] = cur; cur += hi_one;
        }
        if (any_u8q) {
            u8q_addr = cur; cur += lmem_bytes(chosen_tn, H, TiuPrec::Int8);
        }
        const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * ng_h * 4u);
        const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
        const uint32_t dq_b = lmem_bytes(chosen_tn, H, TiuPrec::Bf16);
        const uint32_t sw_one = align64(div_up(chosen_tn, kNpuNum) * kEuBytes);
        const uint32_t dq_sw_addr = cur; cur += std::max(dq_b, sw_slabs * sw_one);
        const uint32_t yt_one = align64(div_up(chosen_tn, kNpuNum) * kEuBytes);
        const uint32_t gate_bf = cur; cur += yt_one;
        const uint32_t up_bf = cur;   cur += yt_one;
        const uint32_t y_one = align64(bf16_eu_stride(chosen_tn) * 2u);
        const uint32_t y_out[2] = {cur, cur + y_one}; cur += 2u * y_one;
        peak_lmem = std::max(peak_lmem, cur);

        struct P1Job {
            uint8_t tag_w, tag_q;
            uint64_t off_gw, off_gq, off_uw, off_uq, off_out;
            uint32_t N_out, n_abs, tn, g_bits, u_bits;
            uint16_t g_sym_zp, u_sym_zp;
        };

        for (uint32_t c = 0; c < num_cores; ++c) {
            CoreCmdStream& st = cmd_buf.core(c);
            std::vector<P1Job> jobs;
            jobs.reserve((cfg.slots.size() + 1u) * div_up(max_core_n, chosen_tn));

            for (size_t s = 0; s < cfg.slots.size(); ++s) {
                const auto& sl = cfg.slots[s];
                if (sl.tag_gate_w != sl.tag_up_w || sl.tag_gate_q != sl.tag_up_q) {
                    throw std::invalid_argument("MoeFfnDecodeConfig: gate and up tags must match per slot");
                }
                const uint64_t dst_row = cfg.offset_moe_swiglu + static_cast<uint64_t>(s) * cfg.ffn_exp_size * 2ULL;
                for (uint32_t ln = 0; ln < exp_n_len[c]; ln += chosen_tn) {
                    uint32_t tn = std::min(chosen_tn, exp_n_len[c] - ln);
                    jobs.push_back(P1Job{
                        sl.tag_gate_w, sl.tag_gate_q,
                        sl.offset_gate_w, sl.offset_gate_q,
                        sl.offset_up_w, sl.offset_up_q,
                        dst_row, cfg.ffn_exp_size, exp_n_start[c] + ln, tn,
                        cfg.gate_bits, cfg.up_bits,
                        cfg.gate_sym_zp, cfg.up_sym_zp
                    });
                }
            }
            if (cfg.has_shared_expert) {
                for (uint32_t ln = 0; ln < sh_n_len[c]; ln += chosen_tn) {
                    uint32_t tn = std::min(chosen_tn, sh_n_len[c] - ln);
                    jobs.push_back(P1Job{
                        cfg.tag_shexp_weights, cfg.tag_shexp_weights,
                        cfg.offset_shexp_gate_w, cfg.offset_shexp_gate_q,
                        cfg.offset_shexp_up_w, cfg.offset_shexp_up_q,
                        cfg.offset_shexp_swiglu, cfg.ffn_shexp_size, sh_n_start[c] + ln, tn,
                        cfg.shexp_gate_bits, cfg.shexp_up_bits,
                        cfg.shexp_gate_sym_zp, cfg.shexp_up_sym_zp
                    });
                }
            }
            if (jobs.empty()) continue;

            // Load X[1, H] ONCE across ALL routed + shared experts!
            st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_norm_x, x_addr));

            auto load_half = [&](const P1Job& jb, bool is_up, uint32_t buf) {
                const uint32_t bits = is_up ? jb.u_bits : jb.g_bits;
                const uint16_t sym_zp = is_up ? jb.u_sym_zp : jb.g_sym_zp;
                const uint64_t off_w = is_up ? jb.off_uw : jb.off_gw;
                const uint64_t off_q = is_up ? jb.off_uq : jb.off_gq;
                const uint32_t p0 = plane0_k_bytes(H, bits);
                const uint32_t p1 = plane1_k_bytes(H, bits);
                st.emit_dma_tensor(make_s2l_2d(jb.tn, p0, p0, DmaFormat::Int8,
                                               jb.tag_w, off_w + static_cast<uint64_t>(jb.n_abs) * p0,
                                               w_addr[buf]));
                if (p1 > 0) {
                    const uint64_t p1_base = off_w + static_cast<uint64_t>(jb.N_out) * p0;
                    st.emit_dma_tensor(make_s2l_2d(jb.tn, p1, p1, DmaFormat::Int8,
                                                   jb.tag_w, p1_base + static_cast<uint64_t>(jb.n_abs) * p1,
                                                   whi_addr[buf]));
                }
                if (bits != 16u) {
                    st.emit_dma_tensor(make_s2l_scale_zp(jb.tn, ng_h, ng_h, jb.tag_q, off_q,
                                                         jb.n_abs, 0, q_addr[buf], sym_zp));
                }
            };
            auto store_job = [&](const P1Job& jb, uint32_t slot) {
                st.emit_dma_tensor(make_l2s_2d(1u, jb.tn, jb.N_out, DmaFormat::Bf16,
                                               y_out[slot], cfg.tag_act,
                                               jb.off_out + static_cast<uint64_t>(jb.n_abs) * 2ULL));
            };

            // Prologue: prefetch W_gate(job 0) into buf 0
            load_half(jobs[0], /*is_up=*/false, 0);

            for (size_t j = 0; j < jobs.size(); ++j) {
                const auto& jb = jobs[j];
                const uint32_t out_slot = static_cast<uint32_t>(j & 1u);

                // Phase A: compute gate(j) from buf 0 || prefetch W_up(j) into buf 1 + store out(j-1)
                st.parallel_begin();
                load_half(jb, /*is_up=*/true, 1);
                if (j > 0) store_job(jobs[j - 1], static_cast<uint32_t>((j - 1) & 1u));

                uint32_t g_w_bf = dq_sw_addr;
                if (jb.g_bits == 16u) {
                    g_w_bf = w_addr[0];
                } else {
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, cfg.group_size, jb.g_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_sw_addr,
                                                  jb.g_sym_zp);
                }
                st.emit_mm2(make_mm2_nt(jb.tn, H, 1u, g_w_bf, x_addr, gate_bf, false, TiuPrec::Bf16));
                st.parallel_end();

                // Phase B: compute up(j) + 64-lane SwiGLU + WcTs || prefetch W_gate(j+1) into buf 0!
                st.parallel_begin();
                if (j + 1 < jobs.size()) load_half(jobs[j + 1], /*is_up=*/false, 0);

                uint32_t u_w_bf = dq_sw_addr;
                if (jb.u_bits == 16u) {
                    u_w_bf = w_addr[1];
                } else {
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, cfg.group_size, jb.u_bits, false,
                                                  w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_sw_addr,
                                                  jb.u_sym_zp);
                }
                st.emit_mm2(make_mm2_nt(jb.tn, H, 1u, u_w_bf, x_addr, up_bf, false, TiuPrec::Bf16));
                emit_lmem_swiglu_transposed(st, jb.tn, 1u, gate_bf, up_bf, dq_sw_addr, sw_one, y_out[out_slot],
                                            cfg.glu_act, cfg.glu_alpha, cfg.glu_limit);
                st.parallel_end();
            }

            // Epilogue: store final tile
            store_job(jobs.back(), static_cast<uint32_t>((jobs.size() - 1) & 1u));
        }
    }

    // Single barrier between Phase 1 (all SwiGLUs) and Phase 2 (all DownProjs)!
    cmd_buf.emit_all_cores_barrier(next_msg());

    // ------------------------------------------------------------------------
    // Phase 2: Flattened Cross-Expert Zero-Bubble DownProj Queue!
    //   - 1-DMA EU-aligned routing weights + 1 LBc across all 16 lanes
    //   - 1-DMA contiguous x_swiglu preload for all experts
    //   - Direct FP32 sMM2_NT + 16-lane transposed FP32 accumulation (ZERO per-expert WcTs/Cast!)
    //   - Unlocked tn up to cfg.max_phase2_tn (default 256)
    // ------------------------------------------------------------------------
    {
        uint32_t core_n_start[kCoreNum] = {0}, core_n_len[kCoreNum] = {0};
        partition_cores(H, num_cores, core_n_start, core_n_len, /*prefer_multiple_16=*/true);
        const uint32_t max_core_n = *std::max_element(core_n_len, core_n_len + num_cores);

        const uint32_t max_k = cfg.has_shared_expert
                                   ? std::max(cfg.ffn_exp_size, cfg.ffn_shexp_size)
                                   : cfg.ffn_exp_size;
        const uint32_t max_p0 = std::max(
            plane0_k_bytes(cfg.ffn_exp_size, cfg.down_bits),
            cfg.has_shared_expert ? plane0_k_bytes(cfg.ffn_shexp_size, cfg.shexp_down_bits) : 0u);
        const uint32_t max_p1 = std::max(
            plane1_k_bytes(cfg.ffn_exp_size, cfg.down_bits),
            cfg.has_shared_expert ? plane1_k_bytes(cfg.ffn_shexp_size, cfg.shexp_down_bits) : 0u);
        const bool any_split = (max_p1 > 0);
        const bool any_u8q = any_split ||
                             is_mxfp4_weight(cfg.down_bits, cfg.down_sym_zp) ||
                             (cfg.has_shared_expert &&
                              is_mxfp4_weight(cfg.shexp_down_bits, cfg.shexp_down_sym_zp));
        const uint32_t max_ng = max_k / cfg.group_size;
        const uint32_t n_slots = static_cast<uint32_t>(cfg.slots.size());
        const uint32_t n_ws_entries = n_slots + (cfg.has_shared_expert ? 1u : 0u);
        const uint32_t x_all_routed_bytes = align64(n_slots * cfg.ffn_exp_size * 2u);
        const bool preload_all_x = (x_all_routed_bytes <= 32u * 1024u);
        const uint32_t sg_tk = std::min<uint32_t>(H, 2048u);

        auto calc_p2_lmem = [&](uint32_t tn) -> uint32_t {
            uint32_t cur = 0;
            cur += lmem_bytes(max_core_n, 1u, TiuPrec::Fp32);            // acc_t_f32 [n_len, 1]
            cur += lmem_bytes(max_core_n, 1u, TiuPrec::Bf16);            // res_t_bf [n_len, 1]
            cur += lmem_bytes(1u, max_core_n, TiuPrec::Bf16);            // out_row_bf [1, n_len]
            cur += lmem_bytes(1u, n_ws_entries * 8u, TiuPrec::Fp32);     // ws_eu_row
            cur += lmem_bytes(kNpuNum, n_ws_entries * 8u, TiuPrec::Fp32);// ws_eu_bc
            if (preload_all_x) {
                cur += x_all_routed_bytes;
                if (cfg.has_shared_expert) cur += lmem_bytes(1u, cfg.ffn_shexp_size, TiuPrec::Bf16);
            } else {
                cur += lmem_bytes(1u, max_k, TiuPrec::Bf16);
            }
            uint32_t work_base = cur;
            uint32_t pipe_sz = 0;
            pipe_sz += 2u * lmem_bytes(tn, max_p0, TiuPrec::Int8);
            if (any_split) {
                pipe_sz += 2u * lmem_bytes(tn, max_p1, TiuPrec::Int8);
            }
            if (any_u8q) {
                pipe_sz += lmem_bytes(tn, max_k, TiuPrec::Int8);
            }
            pipe_sz += 2u * align64(div_up(tn, kNpuNum) * max_ng * 4u);
            pipe_sz += lmem_bytes(tn, max_k, TiuPrec::Bf16);             // dq
            pipe_sz += lmem_bytes(tn, 1u, TiuPrec::Bf16);                // yt_bf
            pipe_sz += lmem_bytes(tn, 1u, TiuPrec::Fp32);                // yt_f32
            uint32_t sg_sz = 0;
            if (cfg.has_shared_expert && cfg.has_shared_gate) {
                sg_sz = lmem_bytes(1u, sg_tk, TiuPrec::Bf16) +
                        2u * lmem_bytes(1u, sg_tk, TiuPrec::Fp32) +
                        5u * lmem_bytes(1u, 1u, TiuPrec::Fp32);
            }
            return work_base + std::max(pipe_sz, sg_sz);
        };

        const uint32_t tn_cap = std::max<uint32_t>(16u, cfg.max_phase2_tn);
        uint32_t chosen_tn = 0;
        for (uint32_t cand : {512u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            if (cand > tn_cap) continue;
            uint32_t tn = std::min(cand, max_core_n);
            if (tn == 0 || (tn % kNpuNum) != 0) continue;
            if ((max_core_n % tn) == 0 && calc_p2_lmem(tn) <= kLaneSize) {
                chosen_tn = tn;
                break;
            }
        }
        if (chosen_tn == 0) {
            for (uint32_t cand : {512u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
                if (cand > tn_cap) continue;
                uint32_t tn = std::min(cand, max_core_n);
                if (tn == 0 || (tn % kNpuNum) != 0) continue;
                if (calc_p2_lmem(tn) <= kLaneSize) {
                    chosen_tn = tn;
                    break;
                }
            }
        }
        if (chosen_tn == 0) {
            throw std::runtime_error("emit_moe_ffn_decode_zerobubble_4core: Phase 2 LMEM overflow");
        }

        uint32_t cur = 0;
        const uint32_t acc_t_f32 = cur;   cur += lmem_bytes(max_core_n, 1u, TiuPrec::Fp32);
        const uint32_t res_t_bf = cur;    cur += lmem_bytes(max_core_n, 1u, TiuPrec::Bf16);
        const uint32_t out_row_bf = cur;  cur += lmem_bytes(1u, max_core_n, TiuPrec::Bf16);
        const uint32_t ws_eu_row = cur;   cur += lmem_bytes(1u, n_ws_entries * 8u, TiuPrec::Fp32);
        const uint32_t ws_eu_bc = cur;    cur += lmem_bytes(kNpuNum, n_ws_entries * 8u, TiuPrec::Fp32);
        const uint32_t x_all_base = cur;
        uint32_t x_shexp_lmem = 0;
        if (preload_all_x) {
            cur += x_all_routed_bytes;
            if (cfg.has_shared_expert) {
                x_shexp_lmem = cur;
                cur += lmem_bytes(1u, cfg.ffn_shexp_size, TiuPrec::Bf16);
            }
        } else {
            cur += lmem_bytes(1u, max_k, TiuPrec::Bf16);
        }

        // Work area: aliases shared-expert gate prologue (runs BEFORE DownProj loop) and DownProj ping-pong!
        // Both zerobubble & onchip Phase 2 work_base blocks match this exact snippet:
        const uint32_t work_base = cur;
        uint32_t pcur = work_base;
        const uint32_t w_one = lmem_bytes(chosen_tn, max_p0, TiuPrec::Int8);
        const uint32_t w_lmem[2] = {pcur, pcur + w_one}; pcur += 2u * w_one;
        uint32_t whi_lmem[2] = {0, 0}, u8q_lmem = 0;
        if (any_split) {
            uint32_t hi_one = lmem_bytes(chosen_tn, max_p1, TiuPrec::Int8);
            whi_lmem[0] = pcur; pcur += hi_one;
            whi_lmem[1] = pcur; pcur += hi_one;
        }
        if (any_u8q) {
            u8q_lmem = pcur; pcur += lmem_bytes(chosen_tn, max_k, TiuPrec::Int8);
        }
        const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * max_ng * 4u);
        const uint32_t q_lmem[2] = {pcur, pcur + q_one}; pcur += 2u * q_one;
        const uint32_t dq_lmem = pcur; pcur += lmem_bytes(chosen_tn, max_k, TiuPrec::Bf16);
        const uint32_t yt_bf = pcur;   pcur += lmem_bytes(chosen_tn, 1u, TiuPrec::Bf16);
        const uint32_t yt_f32 = pcur;  pcur += lmem_bytes(chosen_tn, 1u, TiuPrec::Fp32);

        uint32_t sg_xbf = 0, sg_xf = 0, sg_wf = 0, sg_part = 0, sg_t0 = 0, sg_t1 = 0, sg_t2 = 0, sg_t3 = 0;
        const uint32_t sg_need = (cfg.has_shared_expert && cfg.has_shared_gate)
                                     ? (lmem_bytes(1u, sg_tk, TiuPrec::Bf16) +
                                        2u * lmem_bytes(1u, sg_tk, TiuPrec::Fp32) +
                                        5u * lmem_bytes(1u, 1u, TiuPrec::Fp32))
                                     : 0u;
        // When single-chunk shared gate fits cleanly after Phase 2 pipe buffers, place it
        // non-overlapping so its entire BDC compute + hidden cast + lane_bcast overlap with load_p2_w(jobs[0])!
        const bool overlap_shexp_gate =
            (cfg.has_shared_expert && cfg.has_shared_gate && H <= sg_tk && pcur + sg_need <= kLaneSize);
        uint32_t scur = overlap_shexp_gate ? pcur : work_base;
        if (cfg.has_shared_expert && cfg.has_shared_gate) {
            sg_xbf = scur;  scur += lmem_bytes(1u, sg_tk, TiuPrec::Bf16);
            sg_xf = scur;   scur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
            sg_wf = scur;   scur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
            sg_part = scur; scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t0 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t1 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t2 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t3 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
        }
        peak_lmem = std::max(peak_lmem, std::max(pcur, scur));

        struct P2Job {
            uint8_t tag_w, tag_q;
            uint64_t off_w, off_q, x_ddr_off;
            uint32_t K_in, bits, local_n, n_abs, tn;
            uint16_t sym_zp;
            uint32_t x_lmem;
            uint32_t ws_bc_addr;
            bool apply_ws;
            bool need_x_dma;
        };

        for (uint32_t c = 0; c < num_cores; ++c) {
            CoreCmdStream& st = cmd_buf.core(c);
            const uint32_t n_base = core_n_start[c];
            const uint32_t n_len = core_n_len[c];
            if (n_len == 0) continue;

            // 1. Load ALL routing weights in 1 burst (when EU-padded) + optional inline shared gate!
            if (cfg.routing_w_eu_padded) {
                st.emit_dma_tensor(make_s2l_2d(1u, n_slots * 8u, n_slots * 8u, DmaFormat::Fp32,
                                               cfg.tag_routing_w, cfg.offset_routing_w, ws_eu_row));
            } else {
                for (uint32_t s = 0; s < n_slots; ++s) {
                    st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                   cfg.tag_routing_w,
                                                   cfg.offset_routing_w + static_cast<uint64_t>(s) * 4ULL,
                                                   ws_eu_row + s * kEuBytes));
                }
            }
            if (cfg.has_shared_expert && cfg.has_shared_gate && !overlap_shexp_gate) {
                emit_inline_shexp_gate_m1(st, H, cfg.tag_act, cfg.offset_norm_x,
                                          cfg.tag_shexp_weights, cfg.offset_shexp_gate_inp, cfg.shared_gate_bf16,
                                          sg_tk, sg_xbf, sg_xf, sg_wf,
                                          ws_eu_row + n_slots * kEuBytes,
                                          sg_part, sg_t0, sg_t1, sg_t2, sg_t3);
                emit_lane_bcast_f32(st, n_ws_entries * 8u, ws_eu_bc, ws_eu_row);
            } else if (overlap_shexp_gate) {
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_norm_x, sg_xbf));
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, cfg.shared_gate_bf16 ? DmaFormat::Bf16 : DmaFormat::Fp32,
                                               cfg.tag_shexp_weights, cfg.offset_shexp_gate_inp,
                                               cfg.shared_gate_bf16 ? sg_xf : sg_wf));
            }

            // 2. Preload ALL x_swiglu[0..k-1] (+ shexp_swiglu) & hidden residual
            if (preload_all_x) {
                st.emit_dma_tensor(make_s2l_2d(1u, n_slots * cfg.ffn_exp_size,
                                               n_slots * cfg.ffn_exp_size, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_moe_swiglu, x_all_base));
                if (cfg.has_shared_expert) {
                    st.emit_dma_tensor(make_s2l_2d(1u, cfg.ffn_shexp_size, cfg.ffn_shexp_size,
                                                   DmaFormat::Bf16, cfg.tag_act, cfg.offset_shexp_swiglu,
                                                   x_shexp_lmem));
                }
            }
            if (cfg.fuse_residual_add) {
                st.emit_dma_tensor(make_s2l_2d(n_len, 1u, 1u, DmaFormat::Bf16,
                                               cfg.tag_act,
                                               cfg.offset_hidden + static_cast<uint64_t>(n_base) * 2ULL,
                                               res_t_bf));
            }

            // 3. Build flat cross-expert DownProj job queue
            std::vector<P2Job> jobs;
            jobs.reserve((n_slots + 1u) * div_up(n_len, chosen_tn));
            for (uint32_t s = 0; s < n_slots; ++s) {
                const auto& sl = cfg.slots[s];
                const uint64_t x_off = cfg.offset_moe_swiglu + static_cast<uint64_t>(s) * cfg.ffn_exp_size * 2ULL;
                const uint32_t xl = preload_all_x ? (x_all_base + s * cfg.ffn_exp_size * 2u) : x_all_base;
                for (uint32_t ln = 0; ln < n_len; ln += chosen_tn) {
                    uint32_t tn = std::min(chosen_tn, n_len - ln);
                    jobs.push_back(P2Job{
                        sl.tag_down_w, sl.tag_down_q, sl.offset_down_w, sl.offset_down_q, x_off,
                        cfg.ffn_exp_size, cfg.down_bits, ln, n_base + ln, tn, cfg.down_sym_zp,
                        xl, ws_eu_bc + s * kEuBytes, /*apply_ws=*/true,
                        /*need_x_dma=*/(!preload_all_x && ln == 0)
                    });
                }
            }
            if (cfg.has_shared_expert) {
                const uint32_t xl = preload_all_x ? x_shexp_lmem : x_all_base;
                for (uint32_t ln = 0; ln < n_len; ln += chosen_tn) {
                    uint32_t tn = std::min(chosen_tn, n_len - ln);
                    jobs.push_back(P2Job{
                        cfg.tag_shexp_weights, cfg.tag_shexp_weights,
                        cfg.offset_shexp_down_w, cfg.offset_shexp_down_q, cfg.offset_shexp_swiglu,
                        cfg.ffn_shexp_size, cfg.shexp_down_bits, ln, n_base + ln, tn, cfg.shexp_down_sym_zp,
                        xl, ws_eu_bc + n_slots * kEuBytes, /*apply_ws=*/cfg.has_shared_gate,
                        /*need_x_dma=*/(!preload_all_x && ln == 0)
                    });
                }
            }

            auto load_p2_w = [&](const P2Job& jb, uint32_t buf) {
                const uint32_t p0 = plane0_k_bytes(jb.K_in, jb.bits);
                const uint32_t p1 = plane1_k_bytes(jb.K_in, jb.bits);
                const uint32_t ng = jb.K_in / cfg.group_size;
                st.emit_dma_tensor(make_s2l_2d(jb.tn, p0, p0, DmaFormat::Int8,
                                               jb.tag_w, jb.off_w + static_cast<uint64_t>(jb.n_abs) * p0,
                                               w_lmem[buf]));
                if (p1 > 0) {
                    const uint64_t p1_base = jb.off_w + static_cast<uint64_t>(H) * p0;
                    st.emit_dma_tensor(make_s2l_2d(jb.tn, p1, p1, DmaFormat::Int8,
                                                   jb.tag_w, p1_base + static_cast<uint64_t>(jb.n_abs) * p1,
                                                   whi_lmem[buf]));
                }
                if (jb.bits != 16u) {
                    st.emit_dma_tensor(make_s2l_scale_zp(jb.tn, ng, ng, jb.tag_q, jb.off_q,
                                                         jb.n_abs, 0, q_lmem[buf], jb.sym_zp));
                }
            };

            // Prologue: prefetch W_down(job 0) into buf 0
            // Overlap load_p2_w(jobs[0]) with hidden cast + ws_eu_bc + inline shared gate BDC compute!
            st.parallel_begin();
            load_p2_w(jobs[0], 0);
            if (cfg.fuse_residual_add) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, n_len, 1u, acc_t_f32, res_t_bf);
            } else {
                emit_ar_zero_f32(st, n_len, 1u, acc_t_f32);
            }
            if (overlap_shexp_gate) {
                if (cfg.shared_gate_bf16) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, sg_wf, sg_xf);
                }
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, sg_xf, sg_xbf);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, H, sg_xf, sg_xf, sg_wf);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, H,
                              ws_eu_row + n_slots * kEuBytes, sg_xf);
                emit_lmem_fp32_sigmoid(st, 1u, 1u, ws_eu_row + n_slots * kEuBytes,
                                       ws_eu_row + n_slots * kEuBytes, sg_t0, sg_t1, sg_t2, sg_t3);
                emit_lane_bcast_f32(st, n_ws_entries * 8u, ws_eu_bc, ws_eu_row);
            } else if (!(cfg.has_shared_expert && cfg.has_shared_gate)) {
                emit_lane_bcast_f32(st, n_ws_entries * 8u, ws_eu_bc, ws_eu_row);
            }
            st.parallel_end();
            for (size_t j = 0; j < jobs.size(); ++j) {
                const auto& jb = jobs[j];
                const uint32_t buf = static_cast<uint32_t>(j & 1u);
                if (jb.need_x_dma) {
                    st.emit_dma_tensor(make_s2l_2d(1u, jb.K_in, jb.K_in, DmaFormat::Bf16,
                                                   cfg.tag_act, jb.x_ddr_off, jb.x_lmem));
                }

                st.parallel_begin();
                if (j + 1 < jobs.size()) {
                    load_p2_w(jobs[j + 1], static_cast<uint32_t>((j + 1) & 1u));
                }

                uint32_t p2_w_bf = dq_lmem;
                if (jb.bits == 16u) {
                    p2_w_bf = w_lmem[buf];
                } else {
                    emit_dequant_weight_tile_lmem(st, jb.tn, jb.K_in, cfg.group_size, jb.bits, false,
                                                  w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_lmem,
                                                  jb.sym_zp);
                }
                // Match CB/Prefill DownProj BF16 rounding + 16-lane FP32 weighted accum -> bit-exact vs B=2..8!
                st.emit_mm2(make_mm2_nt(jb.tn, jb.K_in, 1u, p2_w_bf, jb.x_lmem, yt_bf, false, TiuPrec::Bf16));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, jb.tn, 1u, yt_f32, yt_bf);
                if (jb.apply_ws) {
                    emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, yt_f32, yt_f32, jb.ws_bc_addr);
                }
                const uint32_t acc_tile = acc_t_f32 + (jb.local_n / kNpuNum) * kEuBytes;
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, jb.tn, 1u, acc_tile, acc_tile, yt_f32);
                st.parallel_end();
            }

            // 4. 16-lane Cast BF16 + Single WcTs + 1 contiguous L2S store!
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, n_len, 1u, res_t_bf, acc_t_f32);
            st.emit_cw_bc(make_wc_ts_1d(n_len, res_t_bf, out_row_bf, TiuPrec::Bf16));
            st.emit_dma_tensor(make_l2s_2d(1u, n_len, H, DmaFormat::Bf16,
                                           out_row_bf, cfg.tag_act,
                                           out_ddr_off + static_cast<uint64_t>(n_base) * 2ULL));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}


uint32_t emit_moe_ffn_decode_ep_4core(MultiCoreCmdBuffer& cmd_buf,
                                      const MoeFfnDecodeConfig& cfg,
                                      std::function<uint16_t()>& next_msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t n_slots = static_cast<uint32_t>(cfg.slots.size());
    if (num_cores <= 1u || (n_slots % num_cores) != 0 || cfg.offset_ep_partial == 0) {
        return emit_moe_ffn_decode_zerobubble_4core(cmd_buf, cfg, next_msg);
    }

    const uint32_t H = cfg.hidden_size;
    const uint32_t E_ffn = cfg.ffn_exp_size;
    const uint32_t e_per_core = n_slots / num_cores;
    const uint32_t ng_h = H / cfg.group_size;
    const uint32_t ng_e = E_ffn / cfg.group_size;
    const uint64_t out_ddr_off = (cfg.offset_out == UINT64_MAX) ? cfg.offset_hidden : cfg.offset_out;

    // Verify all routed slots have matching gate/up tags
    for (const auto& sl : cfg.slots) {
        if (sl.tag_gate_w != sl.tag_up_w || sl.tag_gate_q != sl.tag_up_q) {
            throw std::invalid_argument("MoeFfnDecodeConfig: gate and up tags must match per slot");
        }
    }

    // Check Stage A LMEM fit (SwiGLU stays in LMEM -> zero DDR intermediate for routed experts!)
    uint32_t sw_p0 = std::max(plane0_k_bytes(H, cfg.gate_bits), plane0_k_bytes(H, cfg.up_bits));
    uint32_t sw_p1 = std::max(plane1_k_bytes(H, cfg.gate_bits), plane1_k_bytes(H, cfg.up_bits));
    if (cfg.has_shared_expert) {
        sw_p0 = std::max(sw_p0, std::max(plane0_k_bytes(H, cfg.shexp_gate_bits),
                                         plane0_k_bytes(H, cfg.shexp_up_bits)));
        sw_p1 = std::max(sw_p1, std::max(plane1_k_bytes(H, cfg.shexp_gate_bits),
                                         plane1_k_bytes(H, cfg.shexp_up_bits)));
    }
    const uint32_t dn_p0 = plane0_k_bytes(E_ffn, cfg.down_bits);
    const uint32_t dn_p1 = plane1_k_bytes(E_ffn, cfg.down_bits);

    uint32_t sh_n_start[kCoreNum] = {0}, sh_n_len[kCoreNum] = {0};
    uint32_t max_sh_n = 0;
    if (cfg.has_shared_expert) {
        partition_cores(cfg.ffn_shexp_size, num_cores, sh_n_start, sh_n_len, /*prefer_multiple_16=*/true);
        max_sh_n = *std::max_element(sh_n_len, sh_n_len + num_cores);
    }

    const bool sw_u8q = (sw_p1 > 0u) ||
                        is_mxfp4_weight(cfg.gate_bits, cfg.gate_sym_zp) ||
                        is_mxfp4_weight(cfg.up_bits, cfg.up_sym_zp) ||
                        (cfg.has_shared_expert &&
                         (is_mxfp4_weight(cfg.shexp_gate_bits, cfg.shexp_gate_sym_zp) ||
                          is_mxfp4_weight(cfg.shexp_up_bits, cfg.shexp_up_sym_zp)));
    const bool dn_u8q = (dn_p1 > 0u) || is_mxfp4_weight(cfg.down_bits, cfg.down_sym_zp);

    auto calc_ep_a = [&](uint32_t tn_sw, uint32_t tn_dn) -> uint32_t {
        uint32_t cur = 0;
        cur += lmem_bytes(1u, H, TiuPrec::Bf16);                 // x_norm [1, H]
        cur += lmem_bytes(1u, E_ffn, TiuPrec::Bf16);             // swiglu_lmem [1, E_ffn]
        cur += lmem_bytes(1u, n_slots * 8u, TiuPrec::Fp32);      // ws_eu_row
        cur += lmem_bytes(kNpuNum, n_slots * 8u, TiuPrec::Fp32); // ws_eu_bc
        cur += lmem_bytes(H, 1u, TiuPrec::Fp32);                 // acc_t_f32 [H, 1]
        cur += lmem_bytes(1u, H, TiuPrec::Fp32);                 // part_row_f32 [1, H]
        uint32_t w_one = std::max(lmem_bytes(tn_sw, sw_p0, TiuPrec::Int8),
                                  lmem_bytes(tn_dn, dn_p0, TiuPrec::Int8));
        cur += 2u * w_one;
        uint32_t hi_one = std::max(sw_p1 ? lmem_bytes(tn_sw, sw_p1, TiuPrec::Int8) : 0u,
                                   dn_p1 ? lmem_bytes(tn_dn, dn_p1, TiuPrec::Int8) : 0u);
        if (hi_one > 0) {
            cur += 2u * hi_one;
        }
        if (sw_u8q || dn_u8q) {
            cur += std::max(sw_u8q ? lmem_bytes(tn_sw, H, TiuPrec::Int8) : 0u,
                            dn_u8q ? lmem_bytes(tn_dn, E_ffn, TiuPrec::Int8) : 0u);
        }
        uint32_t q_one = std::max(align64(div_up(tn_sw, kNpuNum) * ng_h * 4u),
                                  align64(div_up(tn_dn, kNpuNum) * ng_e * 4u));
        cur += 2u * q_one;
        uint32_t dq_sw = std::max(lmem_bytes(tn_sw, H, TiuPrec::Bf16),
                                  6u * align64(div_up(tn_sw, kNpuNum) * kEuBytes));
        uint32_t dq_dn = lmem_bytes(tn_dn, E_ffn, TiuPrec::Bf16);
        cur += std::max(dq_sw, dq_dn);
        cur += 2u * align64(div_up(tn_sw, kNpuNum) * kEuBytes);  // gate_bf, up_bf
        cur += lmem_bytes(tn_dn, 1u, TiuPrec::Bf16);             // yt_bf
        cur += lmem_bytes(tn_dn, 1u, TiuPrec::Fp32);             // yt_f32
        if (cfg.has_shared_expert) {
            cur += 2u * align64(bf16_eu_stride(tn_sw) * 2u);     // sh_y_out[2]
        }
        return cur;
    };

    uint32_t tn_sw = 0, tn_dn = 0;
    const uint32_t dn_cap = std::max<uint32_t>(16u, cfg.max_phase2_tn);
    for (uint32_t csw : {256u, 192u, 128u, 96u, 64u, 32u, 16u}) {
        if (csw > E_ffn || (E_ffn % csw) != 0) continue;
        if (cfg.has_shared_expert && max_sh_n > 0 && csw > max_sh_n && (max_sh_n % kNpuNum) == 0) continue;
        for (uint32_t cdn : {512u, 256u, 128u, 64u, 32u, 16u}) {
            if (cdn > dn_cap || cdn > H || (H % cdn) != 0) continue;
            // Prefer even tile count for clean zero-bubble handoff into next expert's W_gate[0]
            if (calc_ep_a(csw, cdn) <= kLaneSize) {
                tn_sw = csw;
                tn_dn = cdn;
                break;
            }
        }
        if (tn_sw > 0) break;
    }
    if (tn_sw == 0 || tn_dn == 0) {
        return emit_moe_ffn_decode_zerobubble_4core(cmd_buf, cfg, next_msg);
    }

    uint32_t peak_lmem = 0;

    // ------------------------------------------------------------------------
    // Stage A: Each core runs its own k/4 complete routed experts (SwiGLU in LMEM -> DownProj)
    //          + stores part_c[H] FP32 overlapped with optional Shared Expert SwiGLU!
    // ------------------------------------------------------------------------
    {
        uint32_t cur = 0;
        const uint32_t x_norm = cur;       cur += lmem_bytes(1u, H, TiuPrec::Bf16);
        const uint32_t swiglu_lmem = cur;  cur += lmem_bytes(1u, E_ffn, TiuPrec::Bf16);
        const uint32_t ws_eu_row = cur;    cur += lmem_bytes(1u, n_slots * 8u, TiuPrec::Fp32);
        const uint32_t ws_eu_bc = cur;     cur += lmem_bytes(kNpuNum, n_slots * 8u, TiuPrec::Fp32);
        const uint32_t acc_t_f32 = cur;    cur += lmem_bytes(H, 1u, TiuPrec::Fp32);
        const uint32_t part_row_f32 = cur; cur += lmem_bytes(1u, H, TiuPrec::Fp32);
        const uint32_t w_one = std::max(lmem_bytes(tn_sw, sw_p0, TiuPrec::Int8),
                                        lmem_bytes(tn_dn, dn_p0, TiuPrec::Int8));
        const uint32_t w_lmem[2] = {cur, cur + w_one}; cur += 2u * w_one;
        uint32_t whi_lmem[2] = {0, 0}, u8q_lmem = 0;
        const uint32_t hi_one = std::max(sw_p1 ? lmem_bytes(tn_sw, sw_p1, TiuPrec::Int8) : 0u,
                                         dn_p1 ? lmem_bytes(tn_dn, dn_p1, TiuPrec::Int8) : 0u);
        if (hi_one > 0) {
            whi_lmem[0] = cur; cur += hi_one;
            whi_lmem[1] = cur; cur += hi_one;
        }
        if (sw_u8q || dn_u8q) {
            u8q_lmem = cur;
            cur += std::max(sw_u8q ? lmem_bytes(tn_sw, H, TiuPrec::Int8) : 0u,
                            dn_u8q ? lmem_bytes(tn_dn, E_ffn, TiuPrec::Int8) : 0u);
        }
        const uint32_t q_one = std::max(align64(div_up(tn_sw, kNpuNum) * ng_h * 4u),
                                        align64(div_up(tn_dn, kNpuNum) * ng_e * 4u));
        const uint32_t q_lmem[2] = {cur, cur + q_one}; cur += 2u * q_one;
        const uint32_t sw_one = align64(div_up(tn_sw, kNpuNum) * kEuBytes);
        const uint32_t dq_sw_addr = cur;
        cur += std::max(std::max(lmem_bytes(tn_sw, H, TiuPrec::Bf16), 6u * sw_one),
                        lmem_bytes(tn_dn, E_ffn, TiuPrec::Bf16));
        const uint32_t yt_sw_one = align64(div_up(tn_sw, kNpuNum) * kEuBytes);
        const uint32_t gate_bf = cur; cur += yt_sw_one;
        const uint32_t up_bf = cur;   cur += yt_sw_one;
        const uint32_t yt_bf = cur;   cur += lmem_bytes(tn_dn, 1u, TiuPrec::Bf16);
        const uint32_t yt_f32 = cur;  cur += lmem_bytes(tn_dn, 1u, TiuPrec::Fp32);
        uint32_t sh_y_out[2] = {0, 0};
        if (cfg.has_shared_expert) {
            uint32_t sy = align64(bf16_eu_stride(tn_sw) * 2u);
            sh_y_out[0] = cur; cur += sy;
            sh_y_out[1] = cur; cur += sy;
        }
        peak_lmem = std::max(peak_lmem, cur);

        const uint32_t num_sw_tiles = E_ffn / tn_sw;
        const uint32_t num_dn_tiles = H / tn_dn;
        const bool even_dn_tiles = ((num_dn_tiles & 1u) == 0);

        for (uint32_t c = 0; c < num_cores; ++c) {
            CoreCmdStream& st = cmd_buf.core(c);
            const uint32_t s_begin = c * e_per_core;

            // Load X[1, H] ONCE + routing weights ONCE + zero acc_t_f32[H, 1]!
            st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_norm_x, x_norm));
            if (cfg.routing_w_eu_padded) {
                st.emit_dma_tensor(make_s2l_2d(1u, n_slots * 8u, n_slots * 8u, DmaFormat::Fp32,
                                               cfg.tag_routing_w, cfg.offset_routing_w, ws_eu_row));
            } else {
                for (uint32_t s = 0; s < n_slots; ++s) {
                    st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                                   cfg.tag_routing_w,
                                                   cfg.offset_routing_w + static_cast<uint64_t>(s) * 4ULL,
                                                   ws_eu_row + s * kEuBytes));
                }
            }
            emit_lane_bcast_f32(st, n_slots * 8u, ws_eu_bc, ws_eu_row);
            emit_ar_zero_f32(st, H, 1u, acc_t_f32);

            auto load_sw_w = [&](uint8_t tag_w, uint8_t tag_q, uint64_t off_w, uint64_t off_q,
                                 uint32_t N_tot, uint32_t n_abs, uint32_t tn, uint32_t bits,
                                 uint16_t sym_zp, uint32_t buf) {
                const uint32_t p0 = plane0_k_bytes(H, bits);
                const uint32_t p1 = plane1_k_bytes(H, bits);
                st.emit_dma_tensor(make_s2l_2d(tn, p0, p0, DmaFormat::Int8,
                                               tag_w, off_w + static_cast<uint64_t>(n_abs) * p0,
                                               w_lmem[buf]));
                if (p1 > 0) {
                    const uint64_t p1_base = off_w + static_cast<uint64_t>(N_tot) * p0;
                    st.emit_dma_tensor(make_s2l_2d(tn, p1, p1, DmaFormat::Int8,
                                                   tag_w, p1_base + static_cast<uint64_t>(n_abs) * p1,
                                                   whi_lmem[buf]));
                }
                if (bits != 16u) {
                    st.emit_dma_tensor(make_s2l_scale_zp(tn, ng_h, ng_h, tag_q, off_q, n_abs, 0, q_lmem[buf], sym_zp));
                }
            };
            auto load_dn_w = [&](const MoeDecodeExpertSlot& sl, uint32_t n_abs, uint32_t tn, uint32_t buf) {
                st.emit_dma_tensor(make_s2l_2d(tn, dn_p0, dn_p0, DmaFormat::Int8,
                                               sl.tag_down_w,
                                               sl.offset_down_w + static_cast<uint64_t>(n_abs) * dn_p0,
                                               w_lmem[buf]));
                if (dn_p1 > 0) {
                    const uint64_t p1_base = sl.offset_down_w + static_cast<uint64_t>(H) * dn_p0;
                    st.emit_dma_tensor(make_s2l_2d(tn, dn_p1, dn_p1, DmaFormat::Int8,
                                                   sl.tag_down_w, p1_base + static_cast<uint64_t>(n_abs) * dn_p1,
                                                   whi_lmem[buf]));
                }
                st.emit_dma_tensor(make_s2l_scale_zp(tn, ng_e, ng_e, sl.tag_down_q, sl.offset_down_q,
                                                     n_abs, 0, q_lmem[buf], cfg.down_sym_zp));
            };

            bool gate0_prefetched = false;
            for (uint32_t le = 0; le < e_per_core; ++le) {
                const uint32_t s = s_begin + le;
                const auto& sl = cfg.slots[s];

                if (!gate0_prefetched) {
                    load_sw_w(sl.tag_gate_w, sl.tag_gate_q, sl.offset_gate_w, sl.offset_gate_q,
                              E_ffn, 0, tn_sw, cfg.gate_bits, cfg.gate_sym_zp, 0);
                }
                gate0_prefetched = false;

                // 1. Complete Expert `s` FusedSwiGLU -> writes DIRECTLY into swiglu_lmem[1, E_ffn]!
                for (uint32_t t = 0; t < num_sw_tiles; ++t) {
                    const uint32_t n_off = t * tn_sw;
                    st.parallel_begin();
                    load_sw_w(sl.tag_up_w, sl.tag_up_q, sl.offset_up_w, sl.offset_up_q,
                              E_ffn, n_off, tn_sw, cfg.up_bits, cfg.up_sym_zp, 1);
                    emit_dequant_weight_tile_lmem(st, tn_sw, H, cfg.group_size, cfg.gate_bits, false,
                                                  w_lmem[0], whi_lmem[0], u8q_lmem, q_lmem[0], dq_sw_addr,
                                                  cfg.gate_sym_zp);
                    st.emit_mm2(make_mm2_nt(tn_sw, H, 1u, dq_sw_addr, x_norm, gate_bf, false, TiuPrec::Bf16));
                    st.parallel_end();

                    st.parallel_begin();
                    if (t + 1 < num_sw_tiles) {
                        load_sw_w(sl.tag_gate_w, sl.tag_gate_q, sl.offset_gate_w, sl.offset_gate_q,
                                  E_ffn, (t + 1) * tn_sw, tn_sw, cfg.gate_bits, cfg.gate_sym_zp, 0);
                    } else {
                        // Zero-bubble handoff: prefetch W_down(s, tile 0) into w_lmem[0]!
                        load_dn_w(sl, 0, tn_dn, 0);
                    }
                    emit_dequant_weight_tile_lmem(st, tn_sw, H, cfg.group_size, cfg.up_bits, false,
                                                  w_lmem[1], whi_lmem[1], u8q_lmem, q_lmem[1], dq_sw_addr,
                                                  cfg.up_sym_zp);
                    st.emit_mm2(make_mm2_nt(tn_sw, H, 1u, dq_sw_addr, x_norm, up_bf, false, TiuPrec::Bf16));
                    emit_lmem_swiglu_transposed(st, tn_sw, 1u, gate_bf, up_bf, dq_sw_addr, sw_one,
                                                swiglu_lmem + n_off * 2u);
                    st.parallel_end();
                }

                // 2. Complete Expert `s` DownProj reading directly from swiglu_lmem -> acc_t_f32[H, 1]!
                for (uint32_t t = 0; t < num_dn_tiles; ++t) {
                    const uint32_t n_off = t * tn_dn;
                    const uint32_t buf = t & 1u;

                    st.parallel_begin();
                    if (t + 1 < num_dn_tiles) {
                        load_dn_w(sl, (t + 1) * tn_dn, tn_dn, (t + 1) & 1u);
                    } else if (even_dn_tiles && le + 1 < e_per_core) {
                        const auto& nsl = cfg.slots[s + 1];
                        load_sw_w(nsl.tag_gate_w, nsl.tag_gate_q, nsl.offset_gate_w, nsl.offset_gate_q,
                                  E_ffn, 0, tn_sw, cfg.gate_bits, cfg.gate_sym_zp, 0);
                        gate0_prefetched = true;
                    } else if (even_dn_tiles && cfg.has_shared_expert && sh_n_len[c] > 0) {
                        uint32_t stn = std::min(tn_sw, sh_n_len[c]);
                        load_sw_w(cfg.tag_shexp_weights, cfg.tag_shexp_weights,
                                  cfg.offset_shexp_gate_w, cfg.offset_shexp_gate_q,
                                  cfg.ffn_shexp_size, sh_n_start[c], stn, cfg.shexp_gate_bits,
                                  cfg.shexp_gate_sym_zp, 0);
                        gate0_prefetched = true;
                    }

                    emit_dequant_weight_tile_lmem(st, tn_dn, E_ffn, cfg.group_size, cfg.down_bits, false,
                                                  w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_sw_addr,
                                                  cfg.down_sym_zp);
                    st.emit_mm2(make_mm2_nt(tn_dn, E_ffn, 1u, dq_sw_addr, swiglu_lmem, yt_bf, false, TiuPrec::Bf16));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tn_dn, 1u, yt_f32, yt_bf);
                    emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, tn_dn, 1u,
                                     yt_f32, yt_f32, ws_eu_bc + s * kEuBytes);
                    const uint32_t acc_tile = acc_t_f32 + (n_off / kNpuNum) * kEuBytes;
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tn_dn, 1u, acc_tile, acc_tile, yt_f32);
                    st.parallel_end();
                }
            }

            // Convert Core `c`'s partial sum [H, 1] -> [1, H] FP32
            st.emit_cw_bc(make_wc_ts_1d(H, acc_t_f32, part_row_f32, TiuPrec::Fp32));
            const uint64_t part_ddr = cfg.offset_ep_partial + static_cast<uint64_t>(c) * H * 4ULL;

            if (cfg.has_shared_expert && sh_n_len[c] > 0) {
                const uint32_t num_sh_tiles = div_up(sh_n_len[c], tn_sw);
                if (!gate0_prefetched) {
                    uint32_t stn = std::min(tn_sw, sh_n_len[c]);
                    load_sw_w(cfg.tag_shexp_weights, cfg.tag_shexp_weights,
                              cfg.offset_shexp_gate_w, cfg.offset_shexp_gate_q,
                              cfg.ffn_shexp_size, sh_n_start[c], stn, cfg.shexp_gate_bits,
                              cfg.shexp_gate_sym_zp, 0);
                }
                for (uint32_t t = 0; t < num_sh_tiles; ++t) {
                    const uint32_t ln = t * tn_sw;
                    const uint32_t stn = std::min(tn_sw, sh_n_len[c] - ln);
                    const uint32_t n_abs = sh_n_start[c] + ln;
                    const uint32_t oslot = t & 1u;

                    st.parallel_begin();
                    if (t == 0) {
                        // Overlap storing Core `c`'s 8 KiB partial sum with SharedExp gate(0)!
                        st.emit_dma_tensor(make_l2s_2d(1u, H, H, DmaFormat::Fp32,
                                                       part_row_f32, cfg.tag_act, part_ddr));
                    } else {
                        uint32_t pln = (t - 1) * tn_sw;
                        uint32_t pstn = std::min(tn_sw, sh_n_len[c] - pln);
                        st.emit_dma_tensor(make_l2s_2d(1u, pstn, cfg.ffn_shexp_size, DmaFormat::Bf16,
                                                       sh_y_out[(t - 1) & 1u], cfg.tag_act,
                                                       cfg.offset_shexp_swiglu +
                                                           static_cast<uint64_t>(sh_n_start[c] + pln) * 2ULL));
                    }
                    load_sw_w(cfg.tag_shexp_weights, cfg.tag_shexp_weights,
                              cfg.offset_shexp_up_w, cfg.offset_shexp_up_q,
                              cfg.ffn_shexp_size, n_abs, stn, cfg.shexp_up_bits,
                              cfg.shexp_up_sym_zp, 1);

                    uint32_t sh_g_bf = dq_sw_addr;
                    if (cfg.shexp_gate_bits == 16u) {
                        sh_g_bf = w_lmem[0];
                    } else {
                        emit_dequant_weight_tile_lmem(st, stn, H, cfg.group_size, cfg.shexp_gate_bits, false,
                                                      w_lmem[0], whi_lmem[0], u8q_lmem, q_lmem[0], dq_sw_addr,
                                                      cfg.shexp_gate_sym_zp);
                    }
                    st.emit_mm2(make_mm2_nt(stn, H, 1u, sh_g_bf, x_norm, gate_bf, false, TiuPrec::Bf16));
                    st.parallel_end();

                    st.parallel_begin();
                    if (t + 1 < num_sh_tiles) {
                        uint32_t nln = (t + 1) * tn_sw;
                        uint32_t nstn = std::min(tn_sw, sh_n_len[c] - nln);
                        load_sw_w(cfg.tag_shexp_weights, cfg.tag_shexp_weights,
                                  cfg.offset_shexp_gate_w, cfg.offset_shexp_gate_q,
                                  cfg.ffn_shexp_size, sh_n_start[c] + nln, nstn, cfg.shexp_gate_bits,
                                  cfg.shexp_gate_sym_zp, 0);
                    }
                    uint32_t sh_u_bf = dq_sw_addr;
                    if (cfg.shexp_up_bits == 16u) {
                        sh_u_bf = w_lmem[1];
                    } else {
                        emit_dequant_weight_tile_lmem(st, stn, H, cfg.group_size, cfg.shexp_up_bits, false,
                                                      w_lmem[1], whi_lmem[1], u8q_lmem, q_lmem[1], dq_sw_addr,
                                                      cfg.shexp_up_sym_zp);
                    }
                    st.emit_mm2(make_mm2_nt(stn, H, 1u, sh_u_bf, x_norm, up_bf, false, TiuPrec::Bf16));
                    emit_lmem_swiglu_transposed(st, stn, 1u, gate_bf, up_bf, dq_sw_addr, sw_one, sh_y_out[oslot]);
                    st.parallel_end();
                }
                const uint32_t lln = (num_sh_tiles - 1) * tn_sw;
                const uint32_t lstn = std::min(tn_sw, sh_n_len[c] - lln);
                st.emit_dma_tensor(make_l2s_2d(1u, lstn, cfg.ffn_shexp_size, DmaFormat::Bf16,
                                               sh_y_out[(num_sh_tiles - 1) & 1u], cfg.tag_act,
                                               cfg.offset_shexp_swiglu +
                                                   static_cast<uint64_t>(sh_n_start[c] + lln) * 2ULL));
            } else {
                st.emit_dma_tensor(make_l2s_2d(1u, H, H, DmaFormat::Fp32,
                                               part_row_f32, cfg.tag_act, part_ddr));
            }
        }
    }

    // SINGLE 4-core barrier before lightweight partial reduction (+ optional SharedExp DownProj)!
    cmd_buf.emit_all_cores_barrier(next_msg());

    // ------------------------------------------------------------------------
    // Stage B: N-Core Partial Sum Reduction (+ optional Gated SharedExp DownProj + ResidualAdd2)
    // ------------------------------------------------------------------------
    {
        uint32_t core_n_start[kCoreNum] = {0}, core_n_len[kCoreNum] = {0};
        partition_cores(H, num_cores, core_n_start, core_n_len, /*prefer_multiple_16=*/true);
        const uint32_t max_core_n = *std::max_element(core_n_len, core_n_len + num_cores);

        const uint32_t sh_k = cfg.has_shared_expert ? cfg.ffn_shexp_size : 64u;
        const uint32_t sh_p0 = cfg.has_shared_expert ? plane0_k_bytes(sh_k, cfg.shexp_down_bits) : 0u;
        const uint32_t sh_p1 = cfg.has_shared_expert ? plane1_k_bytes(sh_k, cfg.shexp_down_bits) : 0u;
        const bool sh_u8q_need = cfg.has_shared_expert &&
                                 (sh_p1 > 0u || is_mxfp4_weight(cfg.shexp_down_bits, cfg.shexp_down_sym_zp));
        const uint32_t sh_ng = sh_k / cfg.group_size;
        const uint32_t sg_tk = std::min<uint32_t>(H, 2048u);

        uint32_t sh_tn = std::min<uint32_t>(max_core_n, std::max<uint32_t>(16u, cfg.max_phase2_tn));
        if (cfg.has_shared_expert) {
            for (uint32_t cand : {512u, 256u, 128u, 64u, 32u, 16u}) {
                if (cand > cfg.max_phase2_tn || cand > max_core_n || (max_core_n % cand) != 0) continue;
                uint32_t est = 3u * lmem_bytes(1u, max_core_n, TiuPrec::Fp32) +
                               lmem_bytes(1u, max_core_n, TiuPrec::Bf16) +
                               lmem_bytes(1u, sh_k, TiuPrec::Bf16) +
                               2u * lmem_bytes(cand, sh_p0, TiuPrec::Int8) +
                               (sh_p1 ? (2u * lmem_bytes(cand, sh_p1, TiuPrec::Int8)) : 0u) +
                               (sh_u8q_need ? lmem_bytes(cand, sh_k, TiuPrec::Int8) : 0u) +
                               2u * align64(div_up(cand, kNpuNum) * sh_ng * 4u) +
                               lmem_bytes(cand, sh_k, TiuPrec::Bf16) +
                               lmem_bytes(cand, 1u, TiuPrec::Fp32) +
                               lmem_bytes(1u, cand, TiuPrec::Fp32) +
                               lmem_bytes(1u, sg_tk, TiuPrec::Bf16) +
                               2u * lmem_bytes(1u, sg_tk, TiuPrec::Fp32) +
                               8u * lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32);
                if (est <= kLaneSize) {
                    sh_tn = cand;
                    break;
                }
            }
        }

        uint32_t cur = 0;
        const uint32_t acc_row = cur; cur += lmem_bytes(1u, max_core_n, TiuPrec::Fp32);
        const uint32_t tmp_row = cur; cur += lmem_bytes(1u, max_core_n, TiuPrec::Fp32);
        const uint32_t res_bf = cur;  cur += lmem_bytes(1u, max_core_n, TiuPrec::Bf16);
        uint32_t sh_x = 0, sh_ws_row = 0, sh_ws_bc = 0;
        uint32_t sh_w[2] = {0, 0}, sh_whi[2] = {0, 0}, sh_u8q = 0, sh_q[2] = {0, 0};
        uint32_t sh_dq = 0, sh_yt_bf = 0, sh_yt_f = 0, sh_acc_t = 0;
        uint32_t sg_xbf = 0, sg_xf = 0, sg_wf = 0, sg_part = 0, sg_t0 = 0, sg_t1 = 0, sg_t2 = 0, sg_t3 = 0;
        if (cfg.has_shared_expert) {
            sh_x = cur;      cur += lmem_bytes(1u, sh_k, TiuPrec::Bf16);
            sh_ws_row = cur; cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sh_ws_bc = cur;  cur += lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32);
            sh_acc_t = cur;  cur += lmem_bytes(max_core_n, 1u, TiuPrec::Fp32);
            const uint32_t wbase = cur;
            uint32_t pcur = wbase;
            uint32_t w1 = lmem_bytes(sh_tn, sh_p0, TiuPrec::Int8);
            sh_w[0] = pcur; pcur += w1;
            sh_w[1] = pcur; pcur += w1;
            if (sh_p1 > 0) {
                uint32_t h1 = lmem_bytes(sh_tn, sh_p1, TiuPrec::Int8);
                sh_whi[0] = pcur; pcur += h1;
                sh_whi[1] = pcur; pcur += h1;
            }
            if (sh_u8q_need) {
                sh_u8q = pcur; pcur += lmem_bytes(sh_tn, sh_k, TiuPrec::Int8);
            }
            uint32_t q1 = align64(div_up(sh_tn, kNpuNum) * sh_ng * 4u);
            sh_q[0] = pcur; pcur += q1;
            sh_q[1] = pcur; pcur += q1;
            sh_dq = pcur;    pcur += lmem_bytes(sh_tn, sh_k, TiuPrec::Bf16);
            sh_yt_bf = pcur; pcur += lmem_bytes(sh_tn, 1u, TiuPrec::Bf16);
            sh_yt_f = pcur;  pcur += lmem_bytes(sh_tn, 1u, TiuPrec::Fp32);

            uint32_t scur = wbase;
            if (cfg.has_shared_gate) {
                sg_xbf = scur;  scur += lmem_bytes(1u, sg_tk, TiuPrec::Bf16);
                sg_xf = scur;   scur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
                sg_wf = scur;   scur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
                sg_part = scur; scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
                sg_t0 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
                sg_t1 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
                sg_t2 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
                sg_t3 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            }
            cur = std::max(pcur, scur);
        }
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            CoreCmdStream& st = cmd_buf.core(c);
            const uint32_t n_base = core_n_start[c];
            const uint32_t n_len = core_n_len[c];
            if (n_len == 0) continue;

            // Reduce part_0 + ... + part_{num_cores-1} (+ hidden if fuse_residual_add)
            st.emit_dma_tensor(make_s2l_2d(1u, n_len, H, DmaFormat::Fp32, cfg.tag_act,
                                           cfg.offset_ep_partial + static_cast<uint64_t>(n_base) * 4ULL,
                                           acc_row));
            for (uint32_t pc = 1u; pc < num_cores; ++pc) {
                st.emit_dma_tensor(make_s2l_2d(1u, n_len, H, DmaFormat::Fp32, cfg.tag_act,
                                               cfg.offset_ep_partial +
                                                   (static_cast<uint64_t>(pc) * H + n_base) * 4ULL,
                                               tmp_row));
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, n_len, acc_row, acc_row, tmp_row);
            }
            if (cfg.fuse_residual_add) {
                st.emit_dma_tensor(make_s2l_2d(1u, n_len, H, DmaFormat::Bf16, cfg.tag_act,
                                               cfg.offset_hidden + static_cast<uint64_t>(n_base) * 2ULL,
                                               res_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, n_len, tmp_row, res_bf);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, n_len, acc_row, acc_row, tmp_row);
            }

            if (cfg.has_shared_expert) {
                if (cfg.has_shared_gate) {
                    emit_inline_shexp_gate_m1(st, H, cfg.tag_act, cfg.offset_norm_x,
                                              cfg.tag_shexp_weights, cfg.offset_shexp_gate_inp, cfg.shared_gate_bf16,
                                              sg_tk, sg_xbf, sg_xf, sg_wf,
                                              sh_ws_row, sg_part, sg_t0, sg_t1, sg_t2, sg_t3);
                    emit_lane_bcast_f32(st, 1u, sh_ws_bc, sh_ws_row);
                }
                st.emit_dma_tensor(make_s2l_2d(1u, sh_k, sh_k, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_shexp_swiglu, sh_x));

                const uint32_t n_tiles = div_up(n_len, sh_tn);
                auto load_sh_dn = [&](uint32_t t_idx) {
                    const uint32_t ln = t_idx * sh_tn;
                    const uint32_t tn = std::min(sh_tn, n_len - ln);
                    const uint32_t buf = t_idx & 1u;
                    st.emit_dma_tensor(make_s2l_2d(tn, sh_p0, sh_p0, DmaFormat::Int8,
                                                   cfg.tag_shexp_weights,
                                                   cfg.offset_shexp_down_w +
                                                       static_cast<uint64_t>(n_base + ln) * sh_p0,
                                                   sh_w[buf]));
                    if (sh_p1 > 0) {
                        const uint64_t p1_base = cfg.offset_shexp_down_w + static_cast<uint64_t>(H) * sh_p0;
                        st.emit_dma_tensor(make_s2l_2d(tn, sh_p1, sh_p1, DmaFormat::Int8,
                                                       cfg.tag_shexp_weights,
                                                       p1_base + static_cast<uint64_t>(n_base + ln) * sh_p1,
                                                       sh_whi[buf]));
                    }
                    if (cfg.shexp_down_bits != 16u) {
                        st.emit_dma_tensor(make_s2l_scale_zp(tn, sh_ng, sh_ng, cfg.tag_shexp_weights,
                                                             cfg.offset_shexp_down_q, n_base + ln, 0, sh_q[buf],
                                                             cfg.shexp_down_sym_zp));
                    }
                };

                load_sh_dn(0);
                for (uint32_t t = 0; t < n_tiles; ++t) {
                    const uint32_t ln = t * sh_tn;
                    const uint32_t tn = std::min(sh_tn, n_len - ln);
                    const uint32_t buf = t & 1u;
                    st.parallel_begin();
                    if (t + 1 < n_tiles) load_sh_dn(t + 1);
                    uint32_t sh_d_bf = sh_dq;
                    if (cfg.shexp_down_bits == 16u) {
                        sh_d_bf = sh_w[buf];
                    } else {
                        emit_dequant_weight_tile_lmem(st, tn, sh_k, cfg.group_size, cfg.shexp_down_bits, false,
                                                      sh_w[buf], sh_whi[buf], sh_u8q, sh_q[buf], sh_dq,
                                                      cfg.shexp_down_sym_zp);
                    }
                    const uint32_t dst_t = sh_acc_t + (ln / kNpuNum) * kEuBytes;
                    st.emit_mm2(make_mm2_nt(tn, sh_k, 1u, sh_d_bf, sh_x, sh_yt_bf, false, TiuPrec::Bf16));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tn, 1u, sh_yt_f, sh_yt_bf);
                    if (cfg.has_shared_gate) {
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, tn, 1u, dst_t, sh_yt_f, sh_ws_bc);
                    } else {
                        ArDesc cp;
                        cp.tsk_eu_typ = ArEuType::Copy;
                        cp.tsk_opd_num = 1;
                        cp.opt_res0_prec = TiuPrec::Fp32;
                        cp.opt_opd0_prec = TiuPrec::Fp32;
                        cp.res0_c = static_cast<uint16_t>(tn);
                        cp.res0_w = 1;
                        cp.res0_addr = dst_t;
                        cp.opd0_addr = sh_yt_f;
                        st.emit_ar(cp);
                    }
                    st.parallel_end();
                }
                st.emit_cw_bc(make_wc_ts_1d(n_len, sh_acc_t, tmp_row, TiuPrec::Fp32));
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, n_len, acc_row, acc_row, tmp_row);
            }

            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, n_len, res_bf, acc_row);
            st.emit_dma_tensor(make_l2s_2d(1u, n_len, H, DmaFormat::Bf16,
                                           res_bf, cfg.tag_act,
                                           out_ddr_off + static_cast<uint64_t>(n_base) * 2ULL));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}


} // namespace

uint32_t emit_moe_ffn_decode_4core(MultiCoreCmdBuffer& cmd_buf, const MoeFfnDecodeConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t dim_align = num_cores * 16u;
    if (cfg.hidden_size == 0 || (cfg.hidden_size % dim_align) != 0 ||
        cfg.ffn_exp_size == 0 || (cfg.ffn_exp_size % dim_align) != 0 ||
        cfg.slots.empty()) {
        throw std::invalid_argument("MoeFfnDecodeConfig: hidden/ffn_exp must be multiples of (num_cores*16) and slots non-empty");
    }
    if (cfg.has_shared_expert && (cfg.ffn_shexp_size == 0 || (cfg.ffn_shexp_size % dim_align) != 0)) {
        throw std::invalid_argument("MoeFfnDecodeConfig: ffn_shexp_size must be a multiple of (num_cores*16)");
    }

    uint16_t msg = cfg.base_msg_id;
    std::function<uint16_t()> next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }

    if (cfg.decode_mode == MoeDecodeMode::ZeroBubble) {
        return emit_moe_ffn_decode_zerobubble_4core(cmd_buf, cfg, next_msg);
    }
    if (cfg.decode_mode == MoeDecodeMode::ExpertParallel) {
        return emit_moe_ffn_decode_ep_4core(cmd_buf, cfg, next_msg);
    }

    // Legacy per-expert Phase 1 / Phase 2 baseline (kept for A/B ablation)
    const uint64_t out_ddr_off = (cfg.offset_out == UINT64_MAX) ? cfg.offset_hidden : cfg.offset_out;
    uint32_t peak_lmem = 0;

    // ------------------------------------------------------------------------
    // Phase 1: Barrier-free FusedSwiGLU for all active experts + optional Shared Expert!
    // ------------------------------------------------------------------------
    for (size_t s = 0; s < cfg.slots.size(); ++s) {
        const auto& sl = cfg.slots[s];
        Dq2FusedSwiGluConfig fsg;
        fsg.M = 1u;
        fsg.K = cfg.hidden_size;
        fsg.N = cfg.ffn_exp_size;
        fsg.group_size = cfg.group_size;
        fsg.gate_bits = cfg.gate_bits;
        fsg.up_bits = cfg.up_bits;
        fsg.weight_signed = false;
        fsg.gate_sym_zp_bf16 = cfg.gate_sym_zp;
        fsg.up_sym_zp_bf16 = cfg.up_sym_zp;
        fsg.tag_input = cfg.tag_act;
        fsg.offset_input = cfg.offset_norm_x;
        fsg.tag_output = cfg.tag_act;
        fsg.offset_output = cfg.offset_moe_swiglu + static_cast<uint64_t>(s) * cfg.ffn_exp_size * 2ULL;
        fsg.tag_weight = sl.tag_gate_w;
        fsg.tag_scale_zp = sl.tag_gate_q;
        fsg.offset_gate_w = sl.offset_gate_w;
        fsg.offset_gate_q = sl.offset_gate_q;
        fsg.offset_up_w = sl.offset_up_w;
        fsg.offset_up_q = sl.offset_up_q;
        fsg.emit_barriers = false;
        if (sl.tag_gate_w == sl.tag_up_w && sl.tag_gate_q == sl.tag_up_q) {
            peak_lmem = std::max(peak_lmem, emit_dq2_fused_swiglu_4core(cmd_buf, fsg));
        } else {
            throw std::invalid_argument("MoeFfnDecodeConfig: gate and up tags must match per slot");
        }
    }

    if (cfg.has_shared_expert) {
        Dq2FusedSwiGluConfig sh;
        sh.M = 1u;
        sh.K = cfg.hidden_size;
        sh.N = cfg.ffn_shexp_size;
        sh.group_size = cfg.group_size;
        sh.gate_bits = cfg.shexp_gate_bits;
        sh.up_bits = cfg.shexp_up_bits;
        sh.weight_signed = false;
        sh.gate_sym_zp_bf16 = cfg.shexp_gate_sym_zp;
        sh.up_sym_zp_bf16 = cfg.shexp_up_sym_zp;
        sh.tag_input = cfg.tag_act;
        sh.offset_input = cfg.offset_norm_x;
        sh.tag_output = cfg.tag_act;
        sh.offset_output = cfg.offset_shexp_swiglu;
        sh.tag_weight = cfg.tag_shexp_weights;
        sh.tag_scale_zp = cfg.tag_shexp_weights;
        sh.offset_gate_w = cfg.offset_shexp_gate_w;
        sh.offset_gate_q = cfg.offset_shexp_gate_q;
        sh.offset_up_w = cfg.offset_shexp_up_w;
        sh.offset_up_q = cfg.offset_shexp_up_q;
        sh.emit_barriers = false;
        peak_lmem = std::max(peak_lmem, emit_dq2_fused_swiglu_4core(cmd_buf, sh));
    }

    // Single barrier between all FusedSwiGLUs and all DownProjs!
    cmd_buf.emit_all_cores_barrier(next_msg());

    // ------------------------------------------------------------------------
    // Phase 2: All active experts' DownProj + In-LMEM FP32 Weighted Accumulation
    //        + Optional Gated Shared Expert DownProj + ResidualAdd2!
    // ------------------------------------------------------------------------
    uint32_t core_n_start[kCoreNum] = {0}, core_n_len[kCoreNum] = {0};
    partition_cores(cfg.hidden_size, num_cores, core_n_start, core_n_len, /*prefer_multiple_16=*/true);
    const uint32_t max_core_n = *std::max_element(core_n_len, core_n_len + num_cores);

    const uint32_t max_k = cfg.has_shared_expert
                               ? std::max(cfg.ffn_exp_size, cfg.ffn_shexp_size)
                               : cfg.ffn_exp_size;
    const uint32_t max_p0 = std::max(
        plane0_k_bytes(cfg.ffn_exp_size, cfg.down_bits),
        cfg.has_shared_expert ? plane0_k_bytes(cfg.ffn_shexp_size, cfg.shexp_down_bits) : 0u);
    const uint32_t max_p1 = std::max(
        plane1_k_bytes(cfg.ffn_exp_size, cfg.down_bits),
        cfg.has_shared_expert ? plane1_k_bytes(cfg.ffn_shexp_size, cfg.shexp_down_bits) : 0u);
    const bool any_split = (max_p1 > 0);
    const bool any_u8q = any_split ||
                         is_mxfp4_weight(cfg.down_bits, cfg.down_sym_zp) ||
                         (cfg.has_shared_expert &&
                          is_mxfp4_weight(cfg.shexp_down_bits, cfg.shexp_down_sym_zp));
    const uint32_t max_ng = max_k / cfg.group_size;

    uint32_t chosen_tn = 128u;
    for (uint32_t cand : {128u, 96u, 64u, 48u, 32u, 16u}) {
        uint32_t tn = std::min(cand, max_core_n);
        if ((tn % kNpuNum) != 0) continue;
        uint32_t cur = 0;
        cur += lmem_bytes(1u, max_core_n, TiuPrec::Fp32); // acc_f32 [1, n_len]
        cur += lmem_bytes(1u, max_core_n, TiuPrec::Bf16); // res_bf [1, n_len]
        cur += lmem_bytes(1u, max_k, TiuPrec::Bf16);      // x_bf [1, max_k]
        cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);         // w_scalar
        cur += 2u * lmem_bytes(tn, max_p0, TiuPrec::Int8);
        if (any_split) {
            cur += 2u * lmem_bytes(tn, max_p1, TiuPrec::Int8);
        }
        if (any_u8q) {
            cur += lmem_bytes(tn, max_k, TiuPrec::Int8);
        }
        cur += 2u * align64(div_up(tn, kNpuNum) * max_ng * 4u);
        cur += lmem_bytes(tn, max_k, TiuPrec::Bf16);      // dq
        cur += lmem_bytes(tn, 1u, TiuPrec::Bf16);         // yt
        cur += lmem_bytes(1u, tn, TiuPrec::Bf16);         // y_bf
        cur += lmem_bytes(1u, tn, TiuPrec::Fp32);         // y_f32
        if (cfg.has_shared_expert && cfg.has_shared_gate) {
            uint32_t gk = std::min<uint32_t>(cfg.hidden_size, 2048u);
            cur += lmem_bytes(1u, gk, TiuPrec::Bf16) + 2u * lmem_bytes(1u, gk, TiuPrec::Fp32) +
                   5u * lmem_bytes(1u, 1u, TiuPrec::Fp32);
        }
        if (cur <= kLaneSize) {
            chosen_tn = tn;
            break;
        }
    }

    uint32_t cur = 0;
    const uint32_t acc_f32 = cur; cur += lmem_bytes(1u, max_core_n, TiuPrec::Fp32);
    const uint32_t res_bf = cur;  cur += lmem_bytes(1u, max_core_n, TiuPrec::Bf16);
    const uint32_t x_bf = cur;    cur += lmem_bytes(1u, max_k, TiuPrec::Bf16);
    const uint32_t ws_f32 = cur;  cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
    const uint32_t w_one = lmem_bytes(chosen_tn, max_p0, TiuPrec::Int8);
    const uint32_t w_lmem[2] = {cur, cur + w_one}; cur += 2u * w_one;
    uint32_t whi_lmem[2] = {0, 0}, u8q_lmem = 0;
    if (any_split) {
        uint32_t hi_one = lmem_bytes(chosen_tn, max_p1, TiuPrec::Int8);
        whi_lmem[0] = cur; cur += hi_one;
        whi_lmem[1] = cur; cur += hi_one;
    }
    if (any_u8q) {
        u8q_lmem = cur; cur += lmem_bytes(chosen_tn, max_k, TiuPrec::Int8);
    }
    const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * max_ng * 4u);
    const uint32_t q_lmem[2] = {cur, cur + q_one}; cur += 2u * q_one;
    const uint32_t dq_lmem = cur; cur += lmem_bytes(chosen_tn, max_k, TiuPrec::Bf16);
    const uint32_t yt_lmem = cur; cur += lmem_bytes(chosen_tn, 1u, TiuPrec::Bf16);
    const uint32_t y_bf_lmem = cur; cur += lmem_bytes(1u, chosen_tn, TiuPrec::Bf16);
    const uint32_t y_f32_lmem = cur; cur += lmem_bytes(1u, chosen_tn, TiuPrec::Fp32);

    // Shared-expert scalar gate scratch (aliases after expert loop or dedicated tail)
    uint32_t sg_xbf = 0, sg_xf = 0, sg_wf = 0, sg_part = 0, sg_t0 = 0, sg_t1 = 0, sg_t2 = 0, sg_t3 = 0;
    const uint32_t sg_tk = std::min<uint32_t>(cfg.hidden_size, 2048u);
    if (cfg.has_shared_expert && cfg.has_shared_gate) {
        sg_xbf = cur;  cur += lmem_bytes(1u, sg_tk, TiuPrec::Bf16);
        sg_xf = cur;   cur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
        sg_wf = cur;   cur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
        sg_part = cur; cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
        sg_t0 = cur;   cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
        sg_t1 = cur;   cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
        sg_t2 = cur;   cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
        sg_t3 = cur;   cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
    }
    peak_lmem = std::max(peak_lmem, cur);
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_moe_ffn_decode_4core: Phase 2 LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);
        const uint32_t n_base = core_n_start[c];
        const uint32_t n_len = core_n_len[c];
        if (n_len == 0) continue;
        const uint32_t num_n_tiles = div_up(n_len, chosen_tn);

        // 1. Initialize acc_f32[1, n_len] from hidden residual (or NaN-proof zero)
        if (cfg.fuse_residual_add) {
            st.emit_dma_tensor(
                make_s2l_2d(1u, n_len, cfg.hidden_size, DmaFormat::Bf16,
                            cfg.tag_act, cfg.offset_hidden + static_cast<uint64_t>(n_base) * 2ULL,
                            res_bf));
            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, n_len, acc_f32, res_bf);
        } else {
            emit_ar_zero_f32(st, 1u, n_len, acc_f32);
        }

        // Helper: run one DownProj [1, K_in] @ W_down[n_len, K_in]^T and accumulate (* ws_f32 if scale) into acc_f32!
        auto emit_down_accum = [&](uint32_t K_in, uint32_t bits, uint16_t sym_zp,
                                   uint64_t x_ddr_off,
                                   uint8_t tag_w, uint64_t off_w,
                                   uint8_t tag_q, uint64_t off_q,
                                   bool apply_ws_scale) {
            const uint32_t p0 = plane0_k_bytes(K_in, bits);
            const uint32_t p1 = plane1_k_bytes(K_in, bits);
            const uint32_t ng = K_in / cfg.group_size;
            const uint64_t p1_addr_off = off_w + static_cast<uint64_t>(cfg.hidden_size) * p0;

            st.emit_dma_tensor(
                make_s2l_2d(1u, K_in, K_in, DmaFormat::Bf16, cfg.tag_act, x_ddr_off, x_bf));

            auto load_w_tile = [&](uint32_t t_idx) {
                uint32_t local_n = t_idx * chosen_tn;
                uint32_t tn = std::min(chosen_tn, n_len - local_n);
                uint32_t buf = t_idx & 1u;
                st.emit_dma_tensor(
                    make_s2l_2d(tn, p0, p0, DmaFormat::Int8,
                                tag_w, off_w + static_cast<uint64_t>(n_base + local_n) * p0,
                                w_lmem[buf]));
                if (p1 > 0) {
                    st.emit_dma_tensor(
                        make_s2l_2d(tn, p1, p1, DmaFormat::Int8,
                                    tag_w, p1_addr_off + static_cast<uint64_t>(n_base + local_n) * p1,
                                    whi_lmem[buf]));
                }
                if (bits != 16u) {
                    st.emit_dma_tensor(
                        make_s2l_scale_zp(tn, ng, ng, tag_q, off_q, n_base + local_n, 0, q_lmem[buf], sym_zp));
                }
            };

            load_w_tile(0);
            for (uint32_t t = 0; t < num_n_tiles; ++t) {
                const uint32_t local_n = t * chosen_tn;
                const uint32_t tn = std::min(chosen_tn, n_len - local_n);
                const uint32_t buf = t & 1u;

                st.parallel_begin();
                if (t + 1 < num_n_tiles) load_w_tile(t + 1);

                uint32_t dn_w_bf = dq_lmem;
                if (bits == 16u) {
                    dn_w_bf = w_lmem[buf];
                } else {
                    emit_dequant_weight_tile_lmem(st, tn, K_in, cfg.group_size, bits, false,
                                                  w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_lmem,
                                                  sym_zp);
                }
                st.emit_mm2(make_mm2_nt(tn, K_in, 1u, dn_w_bf, x_bf, yt_lmem, false, TiuPrec::Bf16));
                st.emit_cw_bc(make_wc_ts_1d(tn, yt_lmem, y_bf_lmem, TiuPrec::Bf16));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, tn, y_f32_lmem, y_bf_lmem);
                if (apply_ws_scale) {
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, y_f32_lmem, y_f32_lmem, ws_f32);
                }
                // Lane-0 contiguous FP32 slice: local_n is a multiple of 16 -> 64B aligned!
                const uint32_t acc_tile = acc_f32 + local_n * 4u;
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, tn, acc_tile, acc_tile, y_f32_lmem);
                st.parallel_end();
            }
        };

        // 2. All active routed experts' DownProj + weighted accumulation
        for (size_t s = 0; s < cfg.slots.size(); ++s) {
            const auto& sl = cfg.slots[s];
            // Load scalar routing weight w[s] F32 into ws_f32 (lane 0)
            st.emit_dma_tensor(
                make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                            cfg.tag_routing_w, cfg.offset_routing_w + static_cast<uint64_t>(s) * 4ULL,
                            ws_f32));
            emit_down_accum(cfg.ffn_exp_size, cfg.down_bits, cfg.down_sym_zp,
                            cfg.offset_moe_swiglu + static_cast<uint64_t>(s) * cfg.ffn_exp_size * 2ULL,
                            sl.tag_down_w, sl.offset_down_w,
                            sl.tag_down_q, sl.offset_down_q,
                            /*apply_ws_scale=*/true);
        }

        // 3. Optional Shared Expert (with optional inline FP32 Sigmoid scalar gate!)
        if (cfg.has_shared_expert) {
            if (cfg.has_shared_gate) {
                for (uint32_t k_off = 0; k_off < cfg.hidden_size; k_off += sg_tk) {
                    const uint32_t cur_tk = std::min(sg_tk, cfg.hidden_size - k_off);
                    st.emit_dma_tensor(
                        make_s2l_2d(1u, cur_tk, cfg.hidden_size, DmaFormat::Bf16,
                                    cfg.tag_act, cfg.offset_norm_x + static_cast<uint64_t>(k_off) * 2ULL,
                                    sg_xbf));
                    load_shared_gate_weight(st, cur_tk, cfg.hidden_size, k_off, cfg.tag_shexp_weights,
                                            cfg.offset_shexp_gate_inp, cfg.shared_gate_bf16, sg_xf, sg_wf);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, cur_tk, sg_xf, sg_xbf);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, cur_tk, sg_xf, sg_xf, sg_wf);
                    if (k_off == 0) {
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, cur_tk, ws_f32, sg_xf);
                    } else {
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, cur_tk, sg_part, sg_xf);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, ws_f32, ws_f32, sg_part);
                    }
                }
                emit_lmem_fp32_sigmoid(st, 1u, 1u, ws_f32, ws_f32, sg_t0, sg_t1, sg_t2, sg_t3);
            }
            emit_down_accum(cfg.ffn_shexp_size, cfg.shexp_down_bits, cfg.shexp_down_sym_zp,
                            cfg.offset_shexp_swiglu,
                            cfg.tag_shexp_weights, cfg.offset_shexp_down_w,
                            cfg.tag_shexp_weights, cfg.offset_shexp_down_q,
                            /*apply_ws_scale=*/cfg.has_shared_gate);
        }

        // 4. Cast final acc_f32[1, n_len] -> BF16 and write ONCE to DDR!
        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, n_len, res_bf, acc_f32);
        st.emit_dma_tensor(
            make_l2s_2d(1u, n_len, cfg.hidden_size, DmaFormat::Bf16,
                        res_bf, cfg.tag_act, out_ddr_off + static_cast<uint64_t>(n_base) * 2ULL));
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}

// ============================================================================
// On-Chip GDMA_gather 1/2/4-Core Sparse MoE FFN Decode (M = 1, 1-Launch Ready!)
//   Flattened Cross-Expert Zero-Bubble Ping-Pong using hardware DMA_gather (0x7)
//   indexed directly by LMEM top_idx_eu[r * 32B] on Expert-Major N-Sliced DDR weights.
// ============================================================================

void emit_moe_routed_rows(MultiCoreCmdBuffer& cmd, const MoeRouterTopKConfig& router,
                          const MoeFfnOnChipDecodeConfig& ffn, uint16_t& msg) {
    if (ffn.hidden_size != router.hidden_size || ffn.top_k != router.top_k ||
        ffn.tag_routing != router.tag_scratch ||
        ffn.n_experts != router.n_experts || !router.emit_end_barrier || !ffn.emit_end_barrier) {
        throw std::invalid_argument("incompatible routed FFN");
    }

    // Overlap Cores 1..3 Shared Expert Phase 1 (gate+up+SwiGLU) with Core 0's serial Top-K (M == 1)!
    // Cores 1..3 are otherwise 100% idle during Core 0 Top-K (~4.3us). Computing a 64-aligned prefix
    // of shexp_swiglu on Cores 1..3 (split [48,48,32] = 128 cols) hides Top-K latency while leaving
    // the remaining (ffn_shexp_size - early_n) cols 100% evenly balanced across all 4 cores in Phase 1.
    uint32_t shexp_early_n = 0u;
    if (router.M == 1u && cmd.num_cores() == 4u && ffn.has_shared_expert &&
        ffn.shexp_phase1_n_start == 0u && ffn.ffn_shexp_size >= 128u &&
        (ffn.ffn_shexp_size % 64u) == 0u &&
        ffn.tag_act == router.tag_input && ffn.offset_norm_x == router.offset_input) {
        const uint32_t H = ffn.hidden_size;
        const uint32_t ng_h = H / ffn.group_size;
        const uint32_t max_p0 = std::max(plane0_k_bytes(H, ffn.shexp_gate_bits),
                                         plane0_k_bytes(H, ffn.shexp_up_bits));
        const uint32_t max_p1 = std::max(plane1_k_bytes(H, ffn.shexp_gate_bits),
                                         plane1_k_bytes(H, ffn.shexp_up_bits));
        const bool any_split = (max_p1 > 0u);
        auto calc_early_lmem = [&](uint32_t tn) -> uint32_t {
            uint32_t cur = 0;
            cur += lmem_bytes(1u, H, TiuPrec::Bf16);
            cur += 2u * lmem_bytes(tn, max_p0, TiuPrec::Int8);
            if (any_split) {
                cur += 2u * lmem_bytes(tn, max_p1, TiuPrec::Int8);
                cur += lmem_bytes(tn, H, TiuPrec::Int8);
            }
            cur += 2u * align64(div_up(tn, kNpuNum) * ng_h * 4u);
            uint32_t dq_b = lmem_bytes(tn, H, TiuPrec::Bf16);
            uint32_t sw_one = align64(div_up(tn, kNpuNum) * kEuBytes);
            cur += std::max(dq_b, 6u * sw_one);
            cur += 2u * align64(div_up(tn, kNpuNum) * kEuBytes);
            cur += 2u * align64(bf16_eu_stride(tn) * 2u);
            return cur;
        };
        uint32_t early_tn = 0u;
        for (uint32_t cand : {32u, 16u}) {
            if (calc_early_lmem(cand) <= kLaneSize) {
                early_tn = cand;
                break;
            }
        }
        // Keep each idle core to <= 1 tile (<= early_tn cols) when ffn_shexp_size <= 256 so Cores 1..3
        // finish strictly inside Core 0's ~4.3us Top-K window (zero Core 0 stall!).
        uint32_t want_early = (ffn.ffn_shexp_size <= 256u && early_tn <= 32u) ? 64u : 128u;
        if (const char* ev = std::getenv("CV84X6_MOE_SHEXP_EARLY_N")) {
            const int v = std::atoi(ev);
            if (v <= 0) want_early = 0u;
            else if (v == 64 || v == 128) want_early = static_cast<uint32_t>(v);
        }
        if (early_tn > 0u && want_early > 0u && ffn.ffn_shexp_size >= want_early) {
            shexp_early_n = want_early;
            MoeRouterTopKConfig r_nobar = router;
            r_nobar.emit_end_barrier = false;
            emit_moe_router_topk_4core(cmd, r_nobar, msg);

            uint32_t cur = 0;
            const uint32_t x_addr = cur; cur += lmem_bytes(1u, H, TiuPrec::Bf16);
            const uint32_t w_one = lmem_bytes(early_tn, max_p0, TiuPrec::Int8);
            const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
            uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
            if (any_split) {
                uint32_t hi_one = lmem_bytes(early_tn, max_p1, TiuPrec::Int8);
                whi_addr[0] = cur; cur += hi_one;
                whi_addr[1] = cur; cur += hi_one;
                u8q_addr = cur; cur += lmem_bytes(early_tn, H, TiuPrec::Int8);
            }
            const uint32_t q_one = align64(div_up(early_tn, kNpuNum) * ng_h * 4u);
            const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
            const uint32_t dq_b = lmem_bytes(early_tn, H, TiuPrec::Bf16);
            const uint32_t sw_one = align64(div_up(early_tn, kNpuNum) * kEuBytes);
            const uint32_t dq_sw_addr = cur; cur += std::max(dq_b, 6u * sw_one);
            const uint32_t yt_one = align64(div_up(early_tn, kNpuNum) * kEuBytes);
            const uint32_t gate_bf = cur; cur += yt_one;
            const uint32_t up_bf = cur;   cur += yt_one;
            const uint32_t y_one = align64(bf16_eu_stride(early_tn) * 2u);
            const uint32_t y_out[2] = {cur, cur + y_one};

            // Partition early cols across idle Cores 1, 2, 3 (all multiples of 16):
            //   64 cols -> [32, 16, 16] (1 tile/core); 128 cols -> [48, 48, 32]
            const uint32_t cs[4] = {0u, 0u, shexp_early_n == 64u ? 32u : 48u, shexp_early_n == 64u ? 48u : 96u};
            const uint32_t c_len[4] = {0u, shexp_early_n == 64u ? 32u : 48u,
                                       shexp_early_n == 64u ? 16u : 48u, shexp_early_n == 64u ? 16u : 32u};
            const uint32_t g_p0 = plane0_k_bytes(H, ffn.shexp_gate_bits);
            const uint32_t g_p1 = plane1_k_bytes(H, ffn.shexp_gate_bits);
            const uint32_t u_p0 = plane0_k_bytes(H, ffn.shexp_up_bits);
            const uint32_t u_p1 = plane1_k_bytes(H, ffn.shexp_up_bits);

            for (uint32_t c = 1u; c < 4u; ++c) {
                CoreCmdStream& st = cmd.core(c);
                struct EarlyJob { uint32_t n_abs, tn; };
                std::vector<EarlyJob> ejobs;
                for (uint32_t ln = 0; ln < c_len[c]; ln += early_tn) {
                    ejobs.push_back({cs[c] + ln, std::min(early_tn, c_len[c] - ln)});
                }
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, ffn.tag_act, ffn.offset_norm_x, x_addr));
                auto load_ehalf = [&](const EarlyJob& jb, bool is_up, uint32_t buf) {
                    const uint32_t p0 = is_up ? u_p0 : g_p0;
                    const uint32_t p1 = is_up ? u_p1 : g_p1;
                    const uint16_t sym_zp = is_up ? ffn.shexp_up_sym_zp : ffn.shexp_gate_sym_zp;
                    const uint64_t off_w = is_up ? ffn.offset_shexp_up_w : ffn.offset_shexp_gate_w;
                    const uint64_t off_q = is_up ? ffn.offset_shexp_up_q : ffn.offset_shexp_gate_q;
                    st.emit_dma_tensor(make_s2l_2d(jb.tn, p0, p0, DmaFormat::Int8,
                                                   ffn.tag_shexp_weights,
                                                   off_w + static_cast<uint64_t>(jb.n_abs) * p0,
                                                   w_addr[buf]));
                    if (p1 > 0u) {
                        const uint64_t p1_base = off_w + static_cast<uint64_t>(ffn.ffn_shexp_size) * p0;
                        st.emit_dma_tensor(make_s2l_2d(jb.tn, p1, p1, DmaFormat::Int8,
                                                       ffn.tag_shexp_weights,
                                                       p1_base + static_cast<uint64_t>(jb.n_abs) * p1,
                                                       whi_addr[buf]));
                    }
                    const uint32_t ebits = is_up ? ffn.shexp_up_bits : ffn.shexp_gate_bits;
                    if (ebits != 16u) {
                        st.emit_dma_tensor(make_s2l_scale_zp(jb.tn, ng_h, ng_h, ffn.tag_shexp_weights, off_q,
                                                             jb.n_abs, 0, q_addr[buf], sym_zp));
                    }
                };
                auto store_ejob = [&](const EarlyJob& jb, uint32_t slot) {
                    st.emit_dma_tensor(make_l2s_2d(1u, jb.tn, ffn.ffn_shexp_size, DmaFormat::Bf16,
                                                   y_out[slot], ffn.tag_act,
                                                   ffn.offset_shexp_swiglu + static_cast<uint64_t>(jb.n_abs) * 2ULL));
                };
                load_ehalf(ejobs[0], /*is_up=*/false, 0u);
                for (size_t j = 0; j < ejobs.size(); ++j) {
                    const auto& jb = ejobs[j];
                    const uint32_t out_slot = static_cast<uint32_t>(j & 1u);
                    st.parallel_begin();
                    load_ehalf(jb, /*is_up=*/true, 1u);
                    if (j > 0u) store_ejob(ejobs[j - 1u], static_cast<uint32_t>((j - 1u) & 1u));
                    uint32_t eg_w_bf = dq_sw_addr;
                    if (ffn.shexp_gate_bits == 16u) {
                        eg_w_bf = w_addr[0];
                    } else {
                        emit_dequant_weight_tile_lmem(st, jb.tn, H, ffn.group_size, ffn.shexp_gate_bits, false,
                                                      w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_sw_addr,
                                                      ffn.shexp_gate_sym_zp);
                    }
                    st.emit_mm2(make_mm2_nt(jb.tn, H, 1u, eg_w_bf, x_addr, gate_bf, false, TiuPrec::Bf16));
                    st.parallel_end();

                    st.parallel_begin();
                    if (j + 1u < ejobs.size()) load_ehalf(ejobs[j + 1u], /*is_up=*/false, 0u);
                    uint32_t eu_w_bf = dq_sw_addr;
                    if (ffn.shexp_up_bits == 16u) {
                        eu_w_bf = w_addr[1];
                    } else {
                        emit_dequant_weight_tile_lmem(st, jb.tn, H, ffn.group_size, ffn.shexp_up_bits, false,
                                                      w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_sw_addr,
                                                      ffn.shexp_up_sym_zp);
                    }
                    st.emit_mm2(make_mm2_nt(jb.tn, H, 1u, eu_w_bf, x_addr, up_bf, false, TiuPrec::Bf16));
                    emit_lmem_swiglu_transposed(st, jb.tn, 1u, gate_bf, up_bf, dq_sw_addr, sw_one, y_out[out_slot]);
                    st.parallel_end();
                }
                store_ejob(ejobs.back(), static_cast<uint32_t>((ejobs.size() - 1u) & 1u));
            }
            uint16_t bm = msg;
            msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
            cmd.emit_all_cores_barrier(bm);
        }
    }
    if (shexp_early_n == 0u) {
        emit_moe_router_topk_4core(cmd, router, msg);
    }

    auto row_cfg = ffn;
    row_cfg.shexp_phase1_n_start = shexp_early_n;
    for (uint32_t row = 0; row < router.M; ++row) {
        const uint64_t act = uint64_t(row) * router.hidden_size * sizeof(uint16_t);
        const uint64_t route = uint64_t(row) * router.top_k * kEuBytes;
        row_cfg.offset_top_idx_eu = router.offset_top_idx_eu + route;
        row_cfg.offset_top_w_eu = router.offset_top_w_eu + route;
        row_cfg.offset_norm_x = ffn.offset_norm_x + act;
        row_cfg.offset_hidden = ffn.offset_hidden + act;
        if (ffn.offset_out != UINT64_MAX) row_cfg.offset_out = ffn.offset_out + act;
        emit_moe_ffn_decode_onchip_4core(cmd, row_cfg, msg);
    }
}

uint32_t emit_moe_ffn_decode_onchip_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const MoeFfnOnChipDecodeConfig& cfg,
                                          uint16_t& msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t dim_align = num_cores * kNpuNum;
    if (cfg.top_k == 0 || cfg.top_k > cfg.n_experts || cfg.n_experts <= 1u ||
        cfg.group_size == 0 || cfg.hidden_size == 0 || cfg.ffn_exp_size == 0 ||
        (cfg.hidden_size % dim_align) != 0 || (cfg.ffn_exp_size % dim_align) != 0) {
        throw std::invalid_argument("MoeFfnOnChipDecodeConfig: invalid dimensions");
    }
    if (!cfg.gate_sliced.enabled() || !cfg.up_sliced.enabled() || !cfg.down_sliced.enabled()) {
        throw std::invalid_argument("MoeFfnOnChipDecodeConfig: gate/up/down sliced layouts required");
    }

    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }

    const uint32_t H = cfg.hidden_size;
    const uint32_t ng_h = H / cfg.group_size;
    const uint64_t out_ddr_off = (cfg.offset_out == UINT64_MAX) ? cfg.offset_hidden : cfg.offset_out;
    const uint32_t n_slots = cfg.top_k;
    uint32_t peak_lmem = 0;

    // ------------------------------------------------------------------------
    // Phase 1: Flattened Cross-Expert Zero-Bubble FusedSwiGLU via GDMA_gather!
    // ------------------------------------------------------------------------
    {
        uint32_t exp_n_start[kCoreNum] = {0}, exp_n_len[kCoreNum] = {0};
        partition_cores(cfg.ffn_exp_size, num_cores, exp_n_start, exp_n_len, /*prefer_multiple_16=*/true);
        uint32_t sh_n_start[kCoreNum] = {0}, sh_n_len[kCoreNum] = {0};
        const uint32_t sh_p1_rem = (cfg.has_shared_expert && cfg.shexp_phase1_n_start < cfg.ffn_shexp_size)
                                       ? (cfg.ffn_shexp_size - cfg.shexp_phase1_n_start)
                                       : 0u;
        if (sh_p1_rem > 0u) {
            partition_cores(sh_p1_rem, num_cores, sh_n_start, sh_n_len, /*prefer_multiple_16=*/true);
            for (uint32_t c = 0; c < num_cores; ++c) sh_n_start[c] += cfg.shexp_phase1_n_start;
        }
        const uint32_t max_core_n = std::max(
            *std::max_element(exp_n_len, exp_n_len + num_cores),
            sh_p1_rem > 0u ? *std::max_element(sh_n_len, sh_n_len + num_cores) : 0u);
        const uint32_t gu_slice_gcd = gcd_u32(cfg.gate_sliced.slice_n, cfg.up_sliced.slice_n);

        uint32_t max_p0 = std::max(plane0_k_bytes(H, cfg.gate_bits), plane0_k_bytes(H, cfg.up_bits));
        uint32_t max_p1 = std::max(plane1_k_bytes(H, cfg.gate_bits), plane1_k_bytes(H, cfg.up_bits));
        if (cfg.has_shared_expert) {
            max_p0 = std::max(max_p0, std::max(plane0_k_bytes(H, cfg.shexp_gate_bits),
                                               plane0_k_bytes(H, cfg.shexp_up_bits)));
            max_p1 = std::max(max_p1, std::max(plane1_k_bytes(H, cfg.shexp_gate_bits),
                                               plane1_k_bytes(H, cfg.shexp_up_bits)));
        }
        const bool any_split = (max_p1 > 0);
        const bool any_u8q = any_split ||
                             is_mxfp4_weight(cfg.gate_bits, cfg.gate_sym_zp) ||
                             is_mxfp4_weight(cfg.up_bits, cfg.up_sym_zp) ||
                             (cfg.has_shared_expert &&
                              (is_mxfp4_weight(cfg.shexp_gate_bits, cfg.shexp_gate_sym_zp) ||
                               is_mxfp4_weight(cfg.shexp_up_bits, cfg.shexp_up_sym_zp)));

        const uint32_t sw_slabs = glu_transposed_slabs(cfg.glu_act);
        auto calc_p1_lmem = [&](uint32_t tn) -> uint32_t {
            uint32_t cur = 0;
            cur += lmem_bytes(1u, H, TiuPrec::Bf16);                   // x_addr
            cur += align64(n_slots * kEuBytes);                        // idx_eu_lmem
            cur += 2u * lmem_bytes(tn, max_p0, TiuPrec::Int8);         // w[2]
            if (any_split) {
                cur += 2u * lmem_bytes(tn, max_p1, TiuPrec::Int8);     // whi[2]
            }
            if (any_u8q) {
                cur += lmem_bytes(tn, H, TiuPrec::Int8);               // u8q
            }
            cur += 2u * align64(div_up(tn, kNpuNum) * ng_h * 4u);      // q[2]
            uint32_t dq_b = lmem_bytes(tn, H, TiuPrec::Bf16);
            uint32_t sw_one = align64(div_up(tn, kNpuNum) * kEuBytes);
            cur += std::max(dq_b, sw_slabs * sw_one);                  // dq / glu scratch
            cur += 2u * align64(div_up(tn, kNpuNum) * kEuBytes);       // gate_bf, up_bf
            cur += 2u * align64(bf16_eu_stride(tn) * 2u);              // y_out[2]
            if (cfg.has_gate_exps_bias) cur += 2u * lmem_bytes(tn, 1u, TiuPrec::Fp32); // gb_lmem[2]
            if (cfg.has_up_exps_bias) cur += lmem_bytes(tn, 1u, TiuPrec::Fp32);        // ub_lmem
            return cur;
        };

        uint32_t chosen_tn = 0;
        for (uint32_t cand : {256u, 192u, 160u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            uint32_t tn = std::min(cand, std::min(max_core_n, gu_slice_gcd));
            if (tn == 0 || (tn % kNpuNum) != 0) continue;
            if ((gu_slice_gcd % tn) == 0 && (max_core_n % tn) == 0 && calc_p1_lmem(tn) <= kLaneSize) {
                chosen_tn = tn;
                break;
            }
        }
        if (chosen_tn == 0) {
            for (uint32_t cand : {256u, 192u, 160u, 128u, 96u, 64u, 48u, 32u, 16u}) {
                uint32_t tn = std::min(cand, std::min(max_core_n, gu_slice_gcd));
                if (tn == 0 || (tn % kNpuNum) != 0) continue;
                if ((gu_slice_gcd % tn) == 0 && calc_p1_lmem(tn) <= kLaneSize) {
                    chosen_tn = tn;
                    break;
                }
            }
        }
        if (chosen_tn == 0) {
            throw std::runtime_error("emit_moe_ffn_decode_onchip_4core: Phase 1 LMEM overflow");
        }

        uint32_t cur = 0;
        const uint32_t x_addr = cur;      cur += lmem_bytes(1u, H, TiuPrec::Bf16);
        const uint32_t idx_lmem = cur;    cur += align64(n_slots * kEuBytes);
        const uint32_t w_one = lmem_bytes(chosen_tn, max_p0, TiuPrec::Int8);
        const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
        uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
        if (any_split) {
            uint32_t hi_one = lmem_bytes(chosen_tn, max_p1, TiuPrec::Int8);
            whi_addr[0] = cur; cur += hi_one;
            whi_addr[1] = cur; cur += hi_one;
        }
        if (any_u8q) {
            u8q_addr = cur; cur += lmem_bytes(chosen_tn, H, TiuPrec::Int8);
        }
        const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * ng_h * 4u);
        const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
        const uint32_t dq_b = lmem_bytes(chosen_tn, H, TiuPrec::Bf16);
        const uint32_t sw_one = align64(div_up(chosen_tn, kNpuNum) * kEuBytes);
        const uint32_t dq_sw_addr = cur; cur += std::max(dq_b, sw_slabs * sw_one);
        const uint32_t yt_one = align64(div_up(chosen_tn, kNpuNum) * kEuBytes);
        const uint32_t gate_bf = cur; cur += yt_one;
        const uint32_t up_bf = cur;   cur += yt_one;
        const uint32_t y_one = align64(bf16_eu_stride(chosen_tn) * 2u);
        const uint32_t y_out[2] = {cur, cur + y_one}; cur += 2u * y_one;
        uint32_t gb_lmem[2] = {0, 0}, ub_lmem = 0;
        const uint32_t b_col_bytes = lmem_bytes(chosen_tn, 1u, TiuPrec::Fp32);
        if (cfg.has_gate_exps_bias) {
            gb_lmem[0] = cur; cur += b_col_bytes;
            gb_lmem[1] = cur; cur += b_col_bytes;
        }
        if (cfg.has_up_exps_bias) {
            ub_lmem = cur; cur += b_col_bytes;
        }
        peak_lmem = std::max(peak_lmem, cur);

        struct P1Job {
            bool is_shared;
            uint32_t slot_idx;
            uint64_t off_out;
            uint32_t N_out, n_abs, tn, g_bits, u_bits;
            uint16_t g_sym_zp, u_sym_zp;
        };

        for (uint32_t c = 0; c < num_cores; ++c) {
            CoreCmdStream& st = cmd_buf.core(c);
            std::vector<P1Job> jobs;
            jobs.reserve((n_slots + 1u) * div_up(max_core_n, chosen_tn));

            for (uint32_t s = 0; s < n_slots; ++s) {
                const uint64_t dst_row = cfg.offset_moe_swiglu + static_cast<uint64_t>(s) * cfg.ffn_exp_size * 2ULL;
                for (uint32_t ln = 0; ln < exp_n_len[c]; ln += chosen_tn) {
                    const uint32_t tn = std::min(chosen_tn, exp_n_len[c] - ln);
                    jobs.push_back(P1Job{
                        /*is_shared=*/false, s, dst_row, cfg.ffn_exp_size,
                        exp_n_start[c] + ln, tn, cfg.gate_bits, cfg.up_bits,
                        cfg.gate_sym_zp, cfg.up_sym_zp
                    });
                }
            }
            if (cfg.has_shared_expert) {
                for (uint32_t ln = 0; ln < sh_n_len[c]; ln += chosen_tn) {
                    const uint32_t tn = std::min(chosen_tn, sh_n_len[c] - ln);
                    jobs.push_back(P1Job{
                        /*is_shared=*/true, 0u, cfg.offset_shexp_swiglu, cfg.ffn_shexp_size,
                        sh_n_start[c] + ln, tn, cfg.shexp_gate_bits, cfg.shexp_up_bits,
                        cfg.shexp_gate_sym_zp, cfg.shexp_up_sym_zp
                    });
                }
            }
            if (jobs.empty()) continue;

            // Load X[1, H] and top_idx_eu[top_k * 8] ONCE per core!
            st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_norm_x, x_addr));
            st.emit_dma_tensor(make_s2l_2d(1u, n_slots * 8u, n_slots * 8u, DmaFormat::Int32,
                                           cfg.tag_routing, cfg.offset_top_idx_eu, idx_lmem));

            auto load_half = [&](const P1Job& jb, bool is_up, uint32_t buf, uint32_t gb_slot) {
                const uint32_t bits = is_up ? jb.u_bits : jb.g_bits;
                const uint16_t sym_zp = is_up ? jb.u_sym_zp : jb.g_sym_zp;
                const uint32_t p0 = plane0_k_bytes(H, bits);
                const uint32_t p1 = plane1_k_bytes(H, bits);
                if (!jb.is_shared) {
                    const auto& sl = is_up ? cfg.up_sliced : cfg.gate_sliced;
                    const uint32_t s_id = jb.n_abs / sl.slice_n;
                    const uint32_t ln_in = jb.n_abs % sl.slice_n;
                    const uint32_t cur_idx = idx_lmem + jb.slot_idx * kEuBytes;
                    const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
                    st.emit_dma_gather(make_s2l_gather_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_addr[buf], lm_sn));
                    if (p1 > 0) {
                        const uint32_t lm_sn_w1 = ((p1 % kEuBytes) == 0) ? lm_sn : 0u;
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_addr[buf], lm_sn_w1));
                    }
                    st.emit_dma_gather(make_s2l_gather_scale(
                        jb.tn, ng_h, sl.q_exp_stride, sl.n_experts, sym_zp,
                        cfg.tag_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_addr[buf], lm_sn));
                    if (!is_up && cfg.has_gate_exps_bias) {
                        const uint64_t g_str = cfg.gate_exps_bias_stride
                                                   ? cfg.gate_exps_bias_stride
                                                   : static_cast<uint64_t>(cfg.ffn_exp_size) * 4ULL;
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, 4u, g_str, cfg.n_experts,
                            cfg.tag_exps_bias, cfg.offset_gate_exps_bias,
                            jb.n_abs, cur_idx, gb_lmem[gb_slot], 0u));
                    } else if (is_up && cfg.has_up_exps_bias) {
                        const uint64_t u_str = cfg.up_exps_bias_stride
                                                   ? cfg.up_exps_bias_stride
                                                   : static_cast<uint64_t>(cfg.ffn_exp_size) * 4ULL;
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, 4u, u_str, cfg.n_experts,
                            cfg.tag_exps_bias, cfg.offset_up_exps_bias,
                            jb.n_abs, cur_idx, ub_lmem, 0u));
                    }
                } else {
                    const uint64_t off_w = is_up ? cfg.offset_shexp_up_w : cfg.offset_shexp_gate_w;
                    const uint64_t off_q = is_up ? cfg.offset_shexp_up_q : cfg.offset_shexp_gate_q;
                    st.emit_dma_tensor(make_s2l_2d(jb.tn, p0, p0, DmaFormat::Int8,
                                                   cfg.tag_shexp_weights,
                                                   off_w + static_cast<uint64_t>(jb.n_abs) * p0,
                                                   w_addr[buf]));
                    if (p1 > 0) {
                        const uint64_t p1_base = off_w + static_cast<uint64_t>(jb.N_out) * p0;
                        st.emit_dma_tensor(make_s2l_2d(jb.tn, p1, p1, DmaFormat::Int8,
                                                       cfg.tag_shexp_weights,
                                                       p1_base + static_cast<uint64_t>(jb.n_abs) * p1,
                                                       whi_addr[buf]));
                    }
                    if (bits != 16u) {
                        st.emit_dma_tensor(make_s2l_scale_zp(jb.tn, ng_h, ng_h, cfg.tag_shexp_weights, off_q,
                                                             jb.n_abs, 0, q_addr[buf], sym_zp));
                    }
                }
            };
            auto store_job = [&](const P1Job& jb, uint32_t slot) {
                st.emit_dma_tensor(make_l2s_2d(1u, jb.tn, jb.N_out, DmaFormat::Bf16,
                                               y_out[slot], cfg.tag_act,
                                               jb.off_out + static_cast<uint64_t>(jb.n_abs) * 2ULL));
            };

            load_half(jobs[0], /*is_up=*/false, 0, 0);
            for (size_t j = 0; j < jobs.size(); ++j) {
                const auto& jb = jobs[j];
                const uint32_t out_slot = static_cast<uint32_t>(j & 1u);

                st.parallel_begin();
                load_half(jb, /*is_up=*/true, 1, 0);
                if (j > 0) store_job(jobs[j - 1], static_cast<uint32_t>((j - 1) & 1u));

                uint32_t g_w_bf = dq_sw_addr;
                if (jb.g_bits == 16u) {
                    g_w_bf = w_addr[0];
                } else {
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, cfg.group_size, jb.g_bits, false,
                                                  w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_sw_addr,
                                                  jb.g_sym_zp);
                }
                st.emit_mm2(make_mm2_nt(jb.tn, H, 1u, g_w_bf, x_addr, gate_bf, false, TiuPrec::Bf16));
                st.parallel_end();

                st.parallel_begin();
                if (j + 1 < jobs.size()) {
                    load_half(jobs[j + 1], /*is_up=*/false, 0, static_cast<uint32_t>((j + 1) & 1u));
                }

                uint32_t u_w_bf = dq_sw_addr;
                if (jb.u_bits == 16u) {
                    u_w_bf = w_addr[1];
                } else {
                    emit_dequant_weight_tile_lmem(st, jb.tn, H, cfg.group_size, jb.u_bits, false,
                                                  w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_sw_addr,
                                                  jb.u_sym_zp);
                }
                st.emit_mm2(make_mm2_nt(jb.tn, H, 1u, u_w_bf, x_addr, up_bf, false, TiuPrec::Bf16));
                emit_lmem_swiglu_transposed(st, jb.tn, 1u, gate_bf, up_bf, dq_sw_addr, sw_one, y_out[out_slot],
                                            cfg.glu_act, cfg.glu_alpha, cfg.glu_limit,
                                            (!jb.is_shared && cfg.has_gate_exps_bias) ? gb_lmem[out_slot] : 0u,
                                            (!jb.is_shared && cfg.has_up_exps_bias) ? ub_lmem : 0u);
                st.parallel_end();
            }
            store_job(jobs.back(), static_cast<uint32_t>((jobs.size() - 1) & 1u));
        }
    }

    // Single barrier between Phase 1 (SwiGLU) and Phase 2 (DownProj)!
    cmd_buf.emit_all_cores_barrier(next_msg());

    // ------------------------------------------------------------------------
    // Phase 2: Flattened Cross-Expert Zero-Bubble DownProj via GDMA_gather!
    // ------------------------------------------------------------------------
    {
        uint32_t core_n_start[kCoreNum] = {0}, core_n_len[kCoreNum] = {0};
        partition_cores(H, num_cores, core_n_start, core_n_len, /*prefer_multiple_16=*/true);
        const uint32_t max_core_n = *std::max_element(core_n_len, core_n_len + num_cores);
        const uint32_t dn_slice_n = cfg.down_sliced.slice_n;

        const uint32_t max_k = cfg.has_shared_expert
                                   ? std::max(cfg.ffn_exp_size, cfg.ffn_shexp_size)
                                   : cfg.ffn_exp_size;
        const uint32_t max_p0 = std::max(
            plane0_k_bytes(cfg.ffn_exp_size, cfg.down_bits),
            cfg.has_shared_expert ? plane0_k_bytes(cfg.ffn_shexp_size, cfg.shexp_down_bits) : 0u);
        const uint32_t max_p1 = std::max(
            plane1_k_bytes(cfg.ffn_exp_size, cfg.down_bits),
            cfg.has_shared_expert ? plane1_k_bytes(cfg.ffn_shexp_size, cfg.shexp_down_bits) : 0u);
        const bool any_split = (max_p1 > 0);
        const bool any_u8q = any_split ||
                             is_mxfp4_weight(cfg.down_bits, cfg.down_sym_zp) ||
                             (cfg.has_shared_expert &&
                              is_mxfp4_weight(cfg.shexp_down_bits, cfg.shexp_down_sym_zp));
        const uint32_t max_ng = max_k / cfg.group_size;
        const uint32_t n_ws_entries = n_slots + (cfg.has_shared_expert ? 1u : 0u);
        const uint32_t x_all_routed_bytes = align64(n_slots * cfg.ffn_exp_size * 2u);
        const bool preload_all_x = (x_all_routed_bytes <= 32u * 1024u);
        const uint32_t sg_tk = std::min<uint32_t>(H, 2048u);

        auto calc_p2_lmem = [&](uint32_t tn) -> uint32_t {
            uint32_t cur = 0;
            cur += lmem_bytes(max_core_n, 1u, TiuPrec::Fp32);            // acc_t_f32 [n_len, 1]
            cur += lmem_bytes(max_core_n, 1u, TiuPrec::Bf16);            // res_t_bf [n_len, 1]
            cur += lmem_bytes(1u, max_core_n, TiuPrec::Bf16);            // out_row_bf [1, n_len]
            cur += align64(n_slots * kEuBytes);                          // idx_eu_lmem
            cur += lmem_bytes(1u, n_ws_entries * 8u, TiuPrec::Fp32);     // ws_eu_row
            cur += lmem_bytes(kNpuNum, n_ws_entries * 8u, TiuPrec::Fp32);// ws_eu_bc
            if (preload_all_x) {
                cur += x_all_routed_bytes;
                if (cfg.has_shared_expert) cur += lmem_bytes(1u, cfg.ffn_shexp_size, TiuPrec::Bf16);
            } else {
                cur += lmem_bytes(1u, max_k, TiuPrec::Bf16);
            }
            uint32_t work_base = cur;
            uint32_t pipe_sz = 0;
            pipe_sz += 2u * lmem_bytes(tn, max_p0, TiuPrec::Int8);
            if (any_split) {
                pipe_sz += 2u * lmem_bytes(tn, max_p1, TiuPrec::Int8);
            }
            if (any_u8q) {
                pipe_sz += lmem_bytes(tn, max_k, TiuPrec::Int8);
            }
            pipe_sz += 2u * align64(div_up(tn, kNpuNum) * max_ng * 4u);
            pipe_sz += lmem_bytes(tn, max_k, TiuPrec::Bf16);
            pipe_sz += lmem_bytes(tn, 1u, TiuPrec::Bf16);
            pipe_sz += lmem_bytes(tn, 1u, TiuPrec::Fp32);
            if (cfg.has_down_exps_bias) {
                pipe_sz += 2u * lmem_bytes(tn, 1u, TiuPrec::Fp32);
            }
            uint32_t sg_sz = 0;
            if (cfg.has_shared_expert && cfg.has_shared_gate) {
                sg_sz = lmem_bytes(1u, sg_tk, TiuPrec::Bf16) +
                        2u * lmem_bytes(1u, sg_tk, TiuPrec::Fp32) +
                        5u * lmem_bytes(1u, 1u, TiuPrec::Fp32);
            }
            return work_base + std::max(pipe_sz, sg_sz);
        };

        const uint32_t tn_cap = std::max<uint32_t>(16u, std::min(cfg.max_phase2_tn, dn_slice_n));
        uint32_t chosen_tn = 0;
        const uint32_t exact_gcd = gcd_u32(dn_slice_n, max_core_n);
        for (uint32_t div = 1u; div <= 16u && chosen_tn == 0; ++div) {
            if ((exact_gcd % div) != 0) continue;
            const uint32_t tn = exact_gcd / div;
            if (tn > tn_cap || tn < kNpuNum || (tn % kNpuNum) != 0) continue;
            if (calc_p2_lmem(tn) <= kLaneSize) {
                chosen_tn = tn;
            }
        }
        for (uint32_t cand : {512u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            if (chosen_tn != 0) break;
            if (cand > tn_cap) continue;
            uint32_t tn = std::min(cand, max_core_n);
            if (tn == 0 || (tn % kNpuNum) != 0) continue;
            if ((dn_slice_n % tn) == 0 && (max_core_n % tn) == 0 && calc_p2_lmem(tn) <= kLaneSize) {
                chosen_tn = tn;
                break;
            }
        }
        if (chosen_tn == 0) {
            for (uint32_t cand : {512u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
                if (cand > tn_cap) continue;
                uint32_t tn = std::min(cand, max_core_n);
                if (tn == 0 || (tn % kNpuNum) != 0) continue;
                if ((dn_slice_n % tn) == 0 && calc_p2_lmem(tn) <= kLaneSize) {
                    chosen_tn = tn;
                    break;
                }
            }
        }
        if (chosen_tn == 0) {
            throw std::runtime_error("emit_moe_ffn_decode_onchip_4core: Phase 2 LMEM overflow");
        }

        uint32_t cur = 0;
        const uint32_t acc_t_f32 = cur;   cur += lmem_bytes(max_core_n, 1u, TiuPrec::Fp32);
        const uint32_t res_t_bf = cur;    cur += lmem_bytes(max_core_n, 1u, TiuPrec::Bf16);
        const uint32_t out_row_bf = cur;  cur += lmem_bytes(1u, max_core_n, TiuPrec::Bf16);
        const uint32_t idx_lmem = cur;    cur += align64(n_slots * kEuBytes);
        const uint32_t ws_eu_row = cur;   cur += lmem_bytes(1u, n_ws_entries * 8u, TiuPrec::Fp32);
        const uint32_t ws_eu_bc = cur;    cur += lmem_bytes(kNpuNum, n_ws_entries * 8u, TiuPrec::Fp32);
        const uint32_t x_all_base = cur;
        uint32_t x_shexp_lmem = 0;
        if (preload_all_x) {
            cur += x_all_routed_bytes;
            if (cfg.has_shared_expert) {
                x_shexp_lmem = cur;
                cur += lmem_bytes(1u, cfg.ffn_shexp_size, TiuPrec::Bf16);
            }
        } else {
            cur += lmem_bytes(1u, max_k, TiuPrec::Bf16);
        }

        // Both zerobubble & onchip Phase 2 work_base blocks match this exact snippet:
        const uint32_t work_base = cur;
        uint32_t pcur = work_base;
        const uint32_t w_one = lmem_bytes(chosen_tn, max_p0, TiuPrec::Int8);
        const uint32_t w_lmem[2] = {pcur, pcur + w_one}; pcur += 2u * w_one;
        uint32_t whi_lmem[2] = {0, 0}, u8q_lmem = 0;
        if (any_split) {
            uint32_t hi_one = lmem_bytes(chosen_tn, max_p1, TiuPrec::Int8);
            whi_lmem[0] = pcur; pcur += hi_one;
            whi_lmem[1] = pcur; pcur += hi_one;
        }
        if (any_u8q) {
            u8q_lmem = pcur; pcur += lmem_bytes(chosen_tn, max_k, TiuPrec::Int8);
        }
        const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * max_ng * 4u);
        const uint32_t q_lmem[2] = {pcur, pcur + q_one}; pcur += 2u * q_one;
        const uint32_t dq_lmem = pcur; pcur += lmem_bytes(chosen_tn, max_k, TiuPrec::Bf16);
        const uint32_t yt_bf = pcur;   pcur += lmem_bytes(chosen_tn, 1u, TiuPrec::Bf16);
        const uint32_t yt_f32 = pcur;  pcur += lmem_bytes(chosen_tn, 1u, TiuPrec::Fp32);
        uint32_t db_lmem[2] = {0, 0};
        if (cfg.has_down_exps_bias) {
            const uint32_t db_one = lmem_bytes(chosen_tn, 1u, TiuPrec::Fp32);
            db_lmem[0] = pcur; pcur += db_one;
            db_lmem[1] = pcur; pcur += db_one;
        }

        uint32_t sg_xbf = 0, sg_xf = 0, sg_wf = 0, sg_part = 0, sg_t0 = 0, sg_t1 = 0, sg_t2 = 0, sg_t3 = 0;
        const uint32_t sg_need = (cfg.has_shared_expert && cfg.has_shared_gate)
                                     ? (lmem_bytes(1u, sg_tk, TiuPrec::Bf16) +
                                        2u * lmem_bytes(1u, sg_tk, TiuPrec::Fp32) +
                                        5u * lmem_bytes(1u, 1u, TiuPrec::Fp32))
                                     : 0u;
        // When single-chunk shared gate fits cleanly after Phase 2 pipe buffers, place it
        // non-overlapping so its entire BDC compute + hidden cast + lane_bcast overlap with load_p2_w(jobs[0])!
        const bool overlap_shexp_gate =
            (cfg.has_shared_expert && cfg.has_shared_gate && H <= sg_tk && pcur + sg_need <= kLaneSize);
        uint32_t scur = overlap_shexp_gate ? pcur : work_base;
        if (cfg.has_shared_expert && cfg.has_shared_gate) {
            sg_xbf = scur;  scur += lmem_bytes(1u, sg_tk, TiuPrec::Bf16);
            sg_xf = scur;   scur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
            sg_wf = scur;   scur += lmem_bytes(1u, sg_tk, TiuPrec::Fp32);
            sg_part = scur; scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t0 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t1 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t2 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            sg_t3 = scur;   scur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
        }
        peak_lmem = std::max(peak_lmem, std::max(pcur, scur));

        struct P2Job {
            bool is_shared;
            uint32_t slot_idx;
            uint64_t x_ddr_off;
            uint32_t K_in, bits, local_n, n_abs, tn;
            uint16_t sym_zp;
            uint32_t x_lmem;
            uint32_t ws_bc_addr;
            bool apply_ws;
            bool need_x_dma;
        };

        for (uint32_t c = 0; c < num_cores; ++c) {
            CoreCmdStream& st = cmd_buf.core(c);
            const uint32_t n_base = core_n_start[c];
            const uint32_t n_len = core_n_len[c];
            if (n_len == 0) continue;

            // 1. Load top_idx_eu + top_w_eu in 2 tiny bursts (+ optional inline shared gate!)
            st.emit_dma_tensor(make_s2l_2d(1u, n_slots * 8u, n_slots * 8u, DmaFormat::Int32,
                                           cfg.tag_routing, cfg.offset_top_idx_eu, idx_lmem));
            st.emit_dma_tensor(make_s2l_2d(1u, n_slots * 8u, n_slots * 8u, DmaFormat::Fp32,
                                           cfg.tag_routing, cfg.offset_top_w_eu, ws_eu_row));
            if (cfg.has_shared_expert && cfg.has_shared_gate && !overlap_shexp_gate) {
                emit_inline_shexp_gate_m1(st, H, cfg.tag_act, cfg.offset_norm_x,
                                          cfg.tag_shexp_weights, cfg.offset_shexp_gate_inp, cfg.shared_gate_bf16,
                                          sg_tk, sg_xbf, sg_xf, sg_wf,
                                          ws_eu_row + n_slots * kEuBytes,
                                          sg_part, sg_t0, sg_t1, sg_t2, sg_t3);
                emit_lane_bcast_f32(st, n_ws_entries * 8u, ws_eu_bc, ws_eu_row);
            } else if (overlap_shexp_gate) {
                // Prefetch tiny norm_x + gate_inp now; overlap ALL BDC compute with load_p2_w(jobs[0])!
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, cfg.offset_norm_x, sg_xbf));
                st.emit_dma_tensor(make_s2l_2d(1u, H, H, cfg.shared_gate_bf16 ? DmaFormat::Bf16 : DmaFormat::Fp32,
                                               cfg.tag_shexp_weights, cfg.offset_shexp_gate_inp,
                                               cfg.shared_gate_bf16 ? sg_xf : sg_wf));
            }

            // 2. Preload ALL x_swiglu[0..k-1] (+ shexp_swiglu) & hidden residual
            if (preload_all_x) {
                st.emit_dma_tensor(make_s2l_2d(1u, n_slots * cfg.ffn_exp_size,
                                               n_slots * cfg.ffn_exp_size, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_moe_swiglu, x_all_base));
                if (cfg.has_shared_expert) {
                    st.emit_dma_tensor(make_s2l_2d(1u, cfg.ffn_shexp_size, cfg.ffn_shexp_size,
                                                   DmaFormat::Bf16, cfg.tag_act, cfg.offset_shexp_swiglu,
                                                   x_shexp_lmem));
                }
            }
            if (cfg.fuse_residual_add) {
                st.emit_dma_tensor(make_s2l_2d(n_len, 1u, 1u, DmaFormat::Bf16,
                                               cfg.tag_act,
                                               cfg.offset_hidden + static_cast<uint64_t>(n_base) * 2ULL,
                                               res_t_bf));
            }

            // 3. Build flat cross-expert DownProj job queue
            std::vector<P2Job> jobs;
            jobs.reserve((n_slots + 1u) * div_up(n_len, chosen_tn));
            for (uint32_t s = 0; s < n_slots; ++s) {
                const uint64_t x_off = cfg.offset_moe_swiglu + static_cast<uint64_t>(s) * cfg.ffn_exp_size * 2ULL;
                const uint32_t xl = preload_all_x ? (x_all_base + s * cfg.ffn_exp_size * 2u) : x_all_base;
                for (uint32_t ln = 0; ln < n_len; ln += chosen_tn) {
                    const uint32_t tn = std::min(chosen_tn, n_len - ln);
                    jobs.push_back(P2Job{
                        /*is_shared=*/false, s, x_off,
                        cfg.ffn_exp_size, cfg.down_bits, ln, n_base + ln, tn, cfg.down_sym_zp,
                        xl, ws_eu_bc + s * kEuBytes, /*apply_ws=*/true,
                        /*need_x_dma=*/(!preload_all_x && ln == 0)
                    });
                }
            }
            if (cfg.has_shared_expert) {
                const uint32_t xl = preload_all_x ? x_shexp_lmem : x_all_base;
                for (uint32_t ln = 0; ln < n_len; ln += chosen_tn) {
                    const uint32_t tn = std::min(chosen_tn, n_len - ln);
                    jobs.push_back(P2Job{
                        /*is_shared=*/true, 0u, cfg.offset_shexp_swiglu,
                        cfg.ffn_shexp_size, cfg.shexp_down_bits, ln, n_base + ln, tn, cfg.shexp_down_sym_zp,
                        xl, ws_eu_bc + n_slots * kEuBytes, /*apply_ws=*/cfg.has_shared_gate,
                        /*need_x_dma=*/(!preload_all_x && ln == 0)
                    });
                }
            }

            auto load_p2_w = [&](const P2Job& jb, uint32_t buf) {
                const uint32_t p0 = plane0_k_bytes(jb.K_in, jb.bits);
                const uint32_t p1 = plane1_k_bytes(jb.K_in, jb.bits);
                const uint32_t ng = jb.K_in / cfg.group_size;
                if (!jb.is_shared) {
                    const auto& sl = cfg.down_sliced;
                    const uint32_t s_id = jb.n_abs / sl.slice_n;
                    const uint32_t ln_in = jb.n_abs % sl.slice_n;
                    const uint32_t cur_idx = idx_lmem + jb.slot_idx * kEuBytes;
                    const uint32_t lm_sn = sl.lane_major ? sl.slice_n : 0u;
                    st.emit_dma_gather(make_s2l_gather_weight(
                        jb.tn, p0, sl.w0_exp_stride, sl.n_experts,
                        cfg.tag_weights, sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride,
                        ln_in, cur_idx, w_lmem[buf], lm_sn));
                    if (p1 > 0) {
                        const uint32_t lm_sn_w1 = ((p1 % kEuBytes) == 0) ? lm_sn : 0u;
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, p1, sl.w1_exp_stride, sl.n_experts,
                            cfg.tag_weights, sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride,
                            ln_in, cur_idx, whi_lmem[buf], lm_sn_w1));
                    }
                    st.emit_dma_gather(make_s2l_gather_scale(
                        jb.tn, ng, sl.q_exp_stride, sl.n_experts, jb.sym_zp,
                        cfg.tag_weights, sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride,
                        ln_in, cur_idx, q_lmem[buf], lm_sn));
                    if (cfg.has_down_exps_bias) {
                        st.emit_dma_gather(make_s2l_gather_weight(
                            jb.tn, 4u, static_cast<uint64_t>(H) * 4ULL, cfg.n_experts,
                            cfg.tag_exps_bias, cfg.offset_down_exps_bias,
                            jb.n_abs, cur_idx, db_lmem[buf], 0u));
                    }
                } else {
                    st.emit_dma_tensor(make_s2l_2d(jb.tn, p0, p0, DmaFormat::Int8,
                                                   cfg.tag_shexp_weights,
                                                   cfg.offset_shexp_down_w + static_cast<uint64_t>(jb.n_abs) * p0,
                                                   w_lmem[buf]));
                    if (p1 > 0) {
                        const uint64_t p1_base = cfg.offset_shexp_down_w + static_cast<uint64_t>(H) * p0;
                        st.emit_dma_tensor(make_s2l_2d(jb.tn, p1, p1, DmaFormat::Int8,
                                                       cfg.tag_shexp_weights,
                                                       p1_base + static_cast<uint64_t>(jb.n_abs) * p1,
                                                       whi_lmem[buf]));
                    }
                    if (jb.bits != 16u) {
                        st.emit_dma_tensor(make_s2l_scale_zp(jb.tn, ng, ng, cfg.tag_shexp_weights,
                                                             cfg.offset_shexp_down_q,
                                                             jb.n_abs, 0, q_lmem[buf], jb.sym_zp));
                    }
                }
            };

            // Overlap load_p2_w(jobs[0]) with hidden cast + ws_eu_bc + inline shared gate BDC compute!
            st.parallel_begin();
            load_p2_w(jobs[0], 0);
            if (cfg.fuse_residual_add) {
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, n_len, 1u, acc_t_f32, res_t_bf);
            } else {
                emit_ar_zero_f32(st, n_len, 1u, acc_t_f32);
            }
            if (overlap_shexp_gate) {
                if (cfg.shared_gate_bf16) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, sg_wf, sg_xf);
                }
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, H, sg_xf, sg_xbf);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, H, sg_xf, sg_xf, sg_wf);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, H,
                              ws_eu_row + n_slots * kEuBytes, sg_xf);
                emit_lmem_fp32_sigmoid(st, 1u, 1u, ws_eu_row + n_slots * kEuBytes,
                                       ws_eu_row + n_slots * kEuBytes, sg_t0, sg_t1, sg_t2, sg_t3);
                emit_lane_bcast_f32(st, n_ws_entries * 8u, ws_eu_bc, ws_eu_row);
            } else if (!(cfg.has_shared_expert && cfg.has_shared_gate)) {
                emit_lane_bcast_f32(st, n_ws_entries * 8u, ws_eu_bc, ws_eu_row);
            }
            st.parallel_end();
            for (size_t j = 0; j < jobs.size(); ++j) {
                const auto& jb = jobs[j];
                const uint32_t buf = static_cast<uint32_t>(j & 1u);
                if (jb.need_x_dma) {
                    st.emit_dma_tensor(make_s2l_2d(1u, jb.K_in, jb.K_in, DmaFormat::Bf16,
                                                   cfg.tag_act, jb.x_ddr_off, jb.x_lmem));
                }

                st.parallel_begin();
                if (j + 1 < jobs.size()) {
                    load_p2_w(jobs[j + 1], static_cast<uint32_t>((j + 1) & 1u));
                }

                uint32_t oc_w_bf = dq_lmem;
                if (jb.bits == 16u) {
                    oc_w_bf = w_lmem[buf];
                } else {
                    emit_dequant_weight_tile_lmem(st, jb.tn, jb.K_in, cfg.group_size, jb.bits, false,
                                                  w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_lmem,
                                                  jb.sym_zp);
                }
                st.emit_mm2(make_mm2_nt(jb.tn, jb.K_in, 1u, oc_w_bf, jb.x_lmem, yt_bf, false, TiuPrec::Bf16));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, jb.tn, 1u, yt_f32, yt_bf);
                if (!jb.is_shared && cfg.has_down_exps_bias) {
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, jb.tn, 1u, yt_f32, yt_f32, db_lmem[buf]);
                }
                if (jb.apply_ws) {
                    emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, jb.tn, 1u, yt_f32, yt_f32, jb.ws_bc_addr);
                }
                const uint32_t acc_tile = acc_t_f32 + (jb.local_n / kNpuNum) * kEuBytes;
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, jb.tn, 1u, acc_tile, acc_tile, yt_f32);
                st.parallel_end();
            }

            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, n_len, 1u, res_t_bf, acc_t_f32);
            st.emit_cw_bc(make_wc_ts_1d(n_len, res_t_bf, out_row_bf, TiuPrec::Bf16));
            st.emit_dma_tensor(make_l2s_2d(1u, n_len, H, DmaFormat::Bf16,
                                           out_row_bf, cfg.tag_act,
                                           out_ddr_off + static_cast<uint64_t>(n_base) * 2ULL));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}

// ============================================================================
// Thread-Safe Pre-Encoded Bucket Template Cache for Prefill MoE (Bit-Exact!)
// ============================================================================

namespace {

inline float bits_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct BucketTplKey {
    uint8_t kind = 0; // 0 = FusedSwiGLU, 1 = DownProj (Dq2MatMul)
    uint8_t sliced = 0; // 0 = legacy contiguous, 1 = per-core N-sliced (out_n_stride = full N)
    uint32_t num_cores = kCoreNum;
    uint32_t M = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t out_n_stride = 0;
    uint32_t group_size = 32;
    uint32_t bits_a = 4; // gate_bits or down_bits
    uint32_t bits_b = 4; // up_bits or 0
    uint16_t sym_a = 0;  // gate_sym_zp or down_sym_zp
    uint16_t sym_b = 0;  // up_sym_zp or 0
    uint32_t input_rows = 0; // For indexed loads the source height is encoded in GDMA.
    uint32_t lm_slice_a = 0; // >0: gate (or down) lane-major slice_n
    uint32_t lm_slice_b = 0; // >0: up lane-major slice_n
    uint8_t glu_act = 0;     // static_cast<uint8_t>(GluAct) for kind == 0
    uint8_t bias_flags = 0;  // bit0=gate_bias, bit1=up_bias (kind==0); bit2=down_bias (kind==1)
    uint32_t glu_alpha_bits = 0;
    uint32_t glu_limit_bits = 0;

    bool operator==(const BucketTplKey& o) const {
        return kind == o.kind && sliced == o.sliced && num_cores == o.num_cores &&
               M == o.M && K == o.K && N == o.N && out_n_stride == o.out_n_stride &&
               group_size == o.group_size && bits_a == o.bits_a && bits_b == o.bits_b &&
               sym_a == o.sym_a && sym_b == o.sym_b && input_rows == o.input_rows &&
               lm_slice_a == o.lm_slice_a && lm_slice_b == o.lm_slice_b &&
               glu_act == o.glu_act && bias_flags == o.bias_flags &&
               glu_alpha_bits == o.glu_alpha_bits && glu_limit_bits == o.glu_limit_bits;
    }
};

struct BucketTplKeyHash {
    size_t operator()(const BucketTplKey& k) const noexcept {
        uint64_t h = (static_cast<uint64_t>(k.kind) | (static_cast<uint64_t>(k.sliced) << 8) |
                      (static_cast<uint64_t>(k.glu_act) << 16) |
                      (static_cast<uint64_t>(k.bias_flags) << 24)) * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.num_cores);
        mix(k.M);
        mix(k.K);
        mix(k.N);
        mix(k.out_n_stride);
        mix(k.group_size);
        mix(k.bits_a);
        mix(k.bits_b);
        mix((static_cast<uint64_t>(k.sym_a) << 16) | k.sym_b);
        mix(k.input_rows);
        mix((static_cast<uint64_t>(k.lm_slice_a) << 32) | k.lm_slice_b);
        mix((static_cast<uint64_t>(k.glu_alpha_bits) << 32) | k.glu_limit_bits);
        return static_cast<size_t>(h);
    }
};

struct BucketTemplate4Core {
    std::array<CoreCmdTemplate, kCoreNum> cores;
    uint32_t peak_lmem = 0;
};

constexpr uint64_t kTplSentinelShift = 34; // 16 GiB stride per sentinel base inside 40-bit space
inline constexpr uint64_t tpl_sentinel_base(uint8_t kind) {
    return static_cast<uint64_t>(kind + 1u) << kTplSentinelShift;
}

void extract_core_template(const CoreCmdStream& st, uint8_t num_kinds, CoreCmdTemplate& out) {
    out.bdc_bytes = st.bdc_bytes();
    out.gdma_bytes = st.gdma_bytes();
    out.bdc_count = st.bdc_cmd_count();
    out.gdma_count = st.gdma_cmd_count();

    const auto& b_offs = st.bdc_cmd_offsets();
    out.bdc_dep_offs.reserve(b_offs.size());
    for (uint32_t off : b_offs) {
        uint64_t w = 0;
        std::memcpy(&w, out.bdc_bytes.data() + off, sizeof(w));
        if (((w >> 17) & kCmdIdDepEnable) != 0) {
            out.bdc_dep_offs.push_back(off);
        }
    }

    const auto& g_offs = st.gdma_cmd_offsets();
    out.gdma_dep_offs.reserve(g_offs.size());
    out.relocs.reserve(g_offs.size());
    for (size_t idx = 0; idx < g_offs.size(); ++idx) {
        const uint32_t off = g_offs[idx];
        const size_t cmd_sz =
            (idx + 1u < g_offs.size()) ? (g_offs[idx + 1u] - off) : (out.gdma_bytes.size() - off);
        uint32_t w_dep = 0;
        std::memcpy(&w_dep, out.gdma_bytes.data() + off + 8u, sizeof(w_dep));
        if ((w_dep & kCmdIdDepEnable) != 0) {
            out.gdma_dep_offs.push_back(off);
        }
        if (cmd_sz == DmaTensorDesc::kSize) {
            // DMA_gather has a third address, the permutation in activation memory.
            const uint8_t words = (out.gdma_bytes[off + 4u] & 31u) == DmaGatherDesc{}.cmd_type ? 3u : 2u;
            for (uint8_t side = 0; side < words; ++side) {
                uint64_t w = 0;
                std::memcpy(&w, out.gdma_bytes.data() + off + 64u + 8u * side, sizeof(w));
                const uint64_t addr = w & kAddrMask45;
                if (extract_tag(addr) != kTagLocalMem) {
                    const uint64_t raw_off = extract_offset(addr);
                    const uint64_t bucket = raw_off >> kTplSentinelShift;
                    if (bucket >= 1u && bucket <= num_kinds) {
                        const uint8_t kind = static_cast<uint8_t>(bucket - 1u);
                        const uint64_t rel = raw_off - tpl_sentinel_base(kind);
                        out.relocs.push_back(CoreCmdReloc{off, kind, side, rel});
                    }
                }
            }
        }
    }
}

using BucketCache = detail::BoundedCache<BucketTplKey, BucketTemplate4Core, BucketTplKeyHash>;

BucketCache& bucket_cache() {
    // Keep the working set of mixed bit widths and row counts for long
    // prompts. These are host-side descriptors, not persistent ION buffers.
    static BucketCache cache(1024, 128u << 20);
    return cache;
}

std::unique_ptr<BucketTemplate4Core> build_bucket_template_uncached(const BucketTplKey& key) {
    auto built = std::make_unique<BucketTemplate4Core>();
    MultiCoreCmdBuffer tmp(key.num_cores);
    for (uint32_t c = 0; c < key.num_cores; ++c) {
        tmp.core(c).set_record_cmd_offsets(true);
    }

    uint8_t num_kinds = 0;
    if (key.kind == 0) {
        Dq2FusedSwiGluConfig fsg;
        fsg.M = key.M;
        fsg.K = key.K;
        fsg.N = key.N;
        fsg.group_size = key.group_size;
        fsg.gate_bits = key.bits_a;
        fsg.up_bits = key.bits_b;
        fsg.act = static_cast<GluAct>(key.glu_act);
        if (fsg.act == GluAct::SwigluOai) {
            fsg.glu_alpha = bits_to_f32(key.glu_alpha_bits);
            fsg.glu_limit = bits_to_f32(key.glu_limit_bits);
        }
        fsg.weight_signed = false;
        fsg.gate_sym_zp_bf16 = key.sym_a;
        fsg.up_sym_zp_bf16 = key.sym_b;
        fsg.tag_input = 4;
        fsg.offset_input = tpl_sentinel_base(0);
        fsg.tag_output = 4;
        fsg.offset_output = tpl_sentinel_base(1);
        fsg.tag_weight = 9;
        fsg.tag_scale_zp = 9;
        if (key.sliced) {
            // Sliced FusedSwiGLU: 0=in, 1=out, 2=gw0, 3=gw1, 4=gq, 5=uw0, 6=uw1, 7=uq
            num_kinds = 8;
            fsg.weight_per_core_sliced = true;
            fsg.gate_lane_major_slice_n = key.lm_slice_a;
            fsg.up_lane_major_slice_n = key.lm_slice_b;
            fsg.out_n_stride = key.out_n_stride;
            fsg.offset_gate_w = tpl_sentinel_base(2);
            fsg.offset_gate_w_hi = tpl_sentinel_base(3);
            fsg.offset_gate_q = tpl_sentinel_base(4);
            fsg.offset_up_w = tpl_sentinel_base(5);
            fsg.offset_up_w_hi = tpl_sentinel_base(6);
            fsg.offset_up_q = tpl_sentinel_base(7);
        } else {
            // Legacy FusedSwiGLU: 0=in, 1=out, 2=gw, 3=gq, 4=uw, 5=uq
            num_kinds = 6;
            fsg.offset_gate_w = tpl_sentinel_base(2);
            fsg.offset_gate_q = tpl_sentinel_base(3);
            fsg.offset_up_w = tpl_sentinel_base(4);
            fsg.offset_up_q = tpl_sentinel_base(5);
        }
        if (key.input_rows) {
            fsg.input_rows = key.input_rows;
            fsg.offset_input_indices = tpl_sentinel_base(num_kinds++);
        }
        if (key.bias_flags & 1u) {
            fsg.has_gate_bias = true;
            fsg.tag_bias = 9;
            fsg.offset_gate_bias = tpl_sentinel_base(num_kinds++);
        }
        if (key.bias_flags & 2u) {
            fsg.has_up_bias = true;
            fsg.tag_bias = 9;
            fsg.offset_up_bias = tpl_sentinel_base(num_kinds++);
        }
        fsg.emit_barriers = false;
        built->peak_lmem = emit_dq2_fused_swiglu_4core(tmp, fsg);
    } else if (!key.sliced && key.bits_a == 16u) {
        // Legacy BF16 DownProj: 0=in, 1=out, 2=w
        num_kinds = 3;
        Bf16MatMulConfig bm;
        bm.M = key.M;
        bm.K = key.K;
        bm.N = key.N;
        bm.tag_input = 4;
        bm.offset_input = tpl_sentinel_base(0);
        bm.tag_output = 4;
        bm.offset_output = tpl_sentinel_base(1);
        bm.tag_weight = 9;
        bm.offset_weight = tpl_sentinel_base(2);
        bm.emit_barriers = false;
        built->peak_lmem = emit_bf16_matmul_4core(tmp, bm);
        if (key.bias_flags & 4u) {
            BiasAddConfig ba;
            ba.M = key.M;
            ba.N = key.N;
            ba.row_stride = key.out_n_stride;
            ba.tag_input = 4;
            ba.offset_input = tpl_sentinel_base(1);
            ba.tag_bias = 9;
            ba.offset_bias = tpl_sentinel_base(num_kinds++);
            ba.tag_output = 4;
            ba.offset_output = tpl_sentinel_base(1);
            ba.emit_end_barrier = false;
            built->peak_lmem = std::max(built->peak_lmem, emit_bias_add_4core(tmp, ba));
        }
    } else {
        Dq2MatMulConfig dm;
        dm.M = key.M;
        dm.K = key.K;
        dm.N = key.N;
        dm.group_size = key.group_size;
        dm.weight_bits = key.bits_a;
        dm.weight_signed = false;
        dm.sym_zp_bf16 = key.sym_a;
        dm.tag_input = 4;
        dm.offset_input = tpl_sentinel_base(0);
        dm.tag_output = 4;
        dm.offset_output = tpl_sentinel_base(1);
        dm.tag_weight = 9;
        dm.tag_scale_zp = 9;
        if (key.sliced) {
            // Sliced DownProj: 0=in, 1=out, 2=w0, 3=w1, 4=q
            num_kinds = 5;
            dm.weight_per_core_sliced = true;
            dm.weight_lane_major_slice_n = key.lm_slice_a;
            dm.out_n_stride = key.out_n_stride;
            dm.offset_weight = tpl_sentinel_base(2);
            dm.offset_weight_hi = tpl_sentinel_base(3);
            dm.offset_scale_zp = tpl_sentinel_base(4);
        } else {
            // Legacy DownProj: 0=in, 1=out, 2=w, 3=q
            num_kinds = 4;
            dm.offset_weight = tpl_sentinel_base(2);
            dm.offset_scale_zp = tpl_sentinel_base(3);
        }
        dm.allow_k_outer_resident_y = true;
        dm.emit_barriers = false;
        auto tinfo = emit_dq2_matmul_4core(tmp, dm);
        built->peak_lmem = tinfo.peak_lmem_bytes_per_lane;
        if (key.bias_flags & 4u) {
            BiasAddConfig ba;
            ba.M = key.M;
            ba.N = key.N;
            ba.row_stride = key.out_n_stride;
            ba.tag_input = 4;
            ba.offset_input = tpl_sentinel_base(1);
            ba.tag_bias = 9;
            ba.offset_bias = tpl_sentinel_base(num_kinds++);
            ba.tag_output = 4;
            ba.offset_output = tpl_sentinel_base(1);
            ba.emit_end_barrier = false;
            built->peak_lmem = std::max(built->peak_lmem, emit_bias_add_4core(tmp, ba));
        }
    }

    for (uint32_t c = 0; c < key.num_cores; ++c) {
        extract_core_template(tmp.core(c), num_kinds, built->cores[c]);
    }
    return built;
}

BucketCache::Handle get_or_build_bucket_template(const BucketTplKey& key) {
    auto& cache = bucket_cache();
    if (auto hit = cache.find(key)) return hit;
    auto built = build_bucket_template_uncached(key);
    size_t bytes = sizeof(*built);
    for (const auto& c : built->cores) {
        bytes += c.bdc_bytes.capacity() + c.gdma_bytes.capacity() +
                 (c.bdc_dep_offs.capacity() + c.gdma_dep_offs.capacity()) * sizeof(uint32_t) +
                 c.relocs.capacity() * sizeof(CoreCmdReloc);
    }
    return cache.insert(key, std::move(built), bytes);
}

// Pin templates once per wave. Neither eviction nor a different worker
// inserting a competing shape can invalidate the following per-core pass.
std::vector<BucketCache::Handle> resolve_bucket_templates(const std::vector<BucketTplKey>& keys) {
    std::vector<BucketCache::Handle> result(keys.size());
    std::vector<size_t> missing;
    std::vector<std::pair<size_t, size_t>> duplicates;
    for (size_t i = 0; i < keys.size(); ++i) {
        result[i] = bucket_cache().find(keys[i]);
        if (result[i]) continue;
        auto match = std::find_if(missing.begin(), missing.end(),
                                  [&](size_t slot) { return keys[i] == keys[slot]; });
        if (match != missing.end()) duplicates.emplace_back(i, *match);
        else missing.push_back(i);
    }
    if (!missing.empty()) {
        const auto count = static_cast<uint32_t>(std::min<size_t>(kCoreNum, missing.size()));
        get_moe_4core_pool().run_ncore(count, [&](uint32_t c) {
            for (size_t i = c; i < missing.size(); i += count) {
                const auto slot = missing[i];
                result[slot] = get_or_build_bucket_template(keys[slot]);
            }
        });
    }
    for (const auto& pair : duplicates) result[pair.first] = result[pair.second];
    return result;
}

inline void patch_dma_addr64(uint8_t* desc96, bool is_dst, uint64_t addr45) {
    const size_t off = is_dst ? 72u : 64u;
    uint64_t w = 0;
    std::memcpy(&w, desc96 + off, sizeof(w));
    w = (w & ~kAddrMask45) | (addr45 & kAddrMask45);
    std::memcpy(desc96 + off, &w, sizeof(w));
}

} // namespace

// ============================================================================
// Static Shared Expert Prefill/CB Helper (independent of routing -> launch async
// immediately after Router while ARM 4 cores route & build Wave 1!)
// ============================================================================

uint32_t emit_moe_shared_expert_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                              const MoeFfnPrefillConfig& cfg) {
    if (!cfg.has_shared_expert) return 0u;
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t dim_align = num_cores * 16u;
    if (cfg.M == 0 || (cfg.hidden_size % dim_align) != 0 || (cfg.ffn_shexp_size % dim_align) != 0) {
        throw std::invalid_argument("emit_moe_shared_expert_prefill_4core: invalid dimensions");
    }

    uint16_t msg = cfg.base_msg_id;
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }

    uint32_t peak_lmem = 0;
    {
        Dq2FusedSwiGluConfig fsg;
        fsg.M = cfg.M;
        fsg.K = cfg.hidden_size;
        fsg.N = cfg.ffn_shexp_size;
        fsg.group_size = cfg.group_size;
        fsg.gate_bits = cfg.shexp_gate_bits;
        fsg.up_bits = cfg.shexp_up_bits;
        fsg.act = cfg.glu_act;
        fsg.weight_signed = false;
        fsg.gate_sym_zp_bf16 = cfg.shexp_gate_sym_zp;
        fsg.up_sym_zp_bf16 = cfg.shexp_up_sym_zp;
        fsg.tag_input = cfg.tag_act;
        fsg.offset_input = cfg.offset_norm_x;
        fsg.tag_output = cfg.tag_act;
        fsg.offset_output = cfg.offset_shexp_swiglu;
        fsg.tag_weight = cfg.tag_weights;
        fsg.tag_scale_zp = cfg.tag_weights;
        fsg.offset_gate_w = cfg.offset_shexp_gate_w;
        fsg.offset_gate_q = cfg.offset_shexp_gate_q;
        fsg.offset_up_w = cfg.offset_shexp_up_w;
        fsg.offset_up_q = cfg.offset_shexp_up_q;
        fsg.emit_barriers = false;
        peak_lmem = std::max(peak_lmem, emit_dq2_fused_swiglu_4core(cmd_buf, fsg));
    }
    if (cfg.has_shared_gate) {
        MoeSharedGateConfig sg;
        sg.M = cfg.M;
        sg.hidden_size = cfg.hidden_size;
        sg.tag_input = cfg.tag_act;
        sg.offset_input = cfg.offset_norm_x;
        sg.tag_weight = cfg.tag_weights;
        sg.offset_weight = cfg.offset_shexp_gate_inp;
        sg.weight_bf16 = cfg.shared_gate_bf16;
        sg.tag_output = cfg.tag_act;
        sg.offset_output = cfg.offset_shexp_gate_f;
        sg.emit_end_barrier = false;
        peak_lmem = std::max(peak_lmem, emit_moe_shared_gate_4core(cmd_buf, sg));
    }
    cmd_buf.emit_all_cores_barrier(next_msg());

    if (cfg.shexp_down_bits == 16u) {
        Bf16MatMulConfig bm;
        bm.M = cfg.M;
        bm.K = cfg.ffn_shexp_size;
        bm.N = cfg.hidden_size;
        bm.tag_input = cfg.tag_act;
        bm.offset_input = cfg.offset_shexp_swiglu;
        bm.tag_output = cfg.tag_act;
        bm.offset_output = cfg.offset_shexp_out;
        bm.tag_weight = cfg.tag_weights;
        bm.offset_weight = cfg.offset_shexp_down_w;
        bm.emit_barriers = false;
        peak_lmem = std::max(peak_lmem, emit_bf16_matmul_4core(cmd_buf, bm));
    } else {
        Dq2MatMulConfig dm;
        dm.M = cfg.M;
        dm.K = cfg.ffn_shexp_size;
        dm.N = cfg.hidden_size;
        dm.group_size = cfg.group_size;
        dm.weight_bits = cfg.shexp_down_bits;
        dm.weight_signed = false;
        dm.sym_zp_bf16 = cfg.shexp_down_sym_zp;
        dm.tag_input = cfg.tag_act;
        dm.offset_input = cfg.offset_shexp_swiglu;
        dm.tag_output = cfg.tag_act;
        dm.offset_output = cfg.offset_shexp_out;
        dm.tag_weight = cfg.tag_weights;
        dm.tag_scale_zp = cfg.tag_weights;
        dm.offset_weight = cfg.offset_shexp_down_w;
        dm.offset_scale_zp = cfg.offset_shexp_down_q;
        dm.allow_k_outer_resident_y = true;
        dm.emit_barriers = false;
        auto ti = emit_dq2_matmul_4core(cmd_buf, dm);
        peak_lmem = std::max(peak_lmem, ti.peak_lmem_bytes_per_lane);
    }

    if (cfg.apply_shared_gate_to_out && cfg.has_shared_gate) {
        cmd_buf.emit_all_cores_barrier(next_msg());
        uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
        partition_cores(cfg.hidden_size, num_cores, h_start, h_len, /*prefer_multiple_16=*/true);
        const uint32_t max_h = *std::max_element(h_len, h_len + num_cores);
        uint32_t tm_cap = std::min<uint32_t>(cfg.M, 64u);
        auto calc_sz = [&](uint32_t tm) -> uint32_t {
            return align64(div_up(tm, kNpuNum) * align_up(max_h, 16u) * 2u) +
                   align64(div_up(tm, kNpuNum) * align_up(max_h, 8u) * 4u) +
                   align64(div_up(tm, kNpuNum) * kEuBytes);
        };
        while (tm_cap > 16u && calc_sz(tm_cap) > kLaneSize) {
            tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
        }
        const uint32_t y_bf = 0u;
        const uint32_t y_f  = y_bf + align64(div_up(tm_cap, kNpuNum) * align_up(max_h, 16u) * 2u);
        const uint32_t g_f  = y_f  + align64(div_up(tm_cap, kNpuNum) * align_up(max_h, 8u) * 4u);
        const uint32_t end_a = g_f + align64(div_up(tm_cap, kNpuNum) * kEuBytes);
        peak_lmem = std::max(peak_lmem, end_a);
        if (end_a > kLaneSize) {
            throw std::runtime_error("emit_moe_shared_expert_prefill_4core: gate scale LMEM overflow");
        }
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (h_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            const uint32_t hl = h_len[c];
            const uint32_t h0 = h_start[c];
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tm_cap) {
                const uint32_t tm = std::min(tm_cap, cfg.M - m_off);
                st.emit_dma_tensor(make_s2l_2d(tm, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_act,
                                               cfg.offset_shexp_gate_f + static_cast<uint64_t>(m_off) * 4ULL,
                                               g_f));
                const uint64_t y_off = cfg.offset_shexp_out +
                    (static_cast<uint64_t>(m_off) * cfg.hidden_size + h0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, hl, cfg.hidden_size, DmaFormat::Bf16,
                                               cfg.tag_act, y_off, y_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, hl, y_f, y_bf);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, hl, y_f, y_f, g_f);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, hl, y_bf, y_f);
                st.emit_dma_tensor(make_l2s_2d(tm, hl, cfg.hidden_size, DmaFormat::Bf16,
                                               y_bf, cfg.tag_act, y_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}


namespace {

// Helper: Cross-bucket zero-bubble FusedSwiGLU for small buckets (1 <= bk.count <= 16) on one core!
// Double-buffers X[2], W[2], Q[2], Y[2] across all small buckets so W_gate(next) & X(next)
// overlap with up+SwiGLU of current bucket!
// Stripe several full groups of expert inputs over the local lanes.
// Keep the actual MM and sigmoid widths unpadded. The templates reserve
// the maximum workspace, not the precision or reduction length.
constexpr uint32_t kCbRows = 96u;

bool try_plan_cb_swiglu_lmem(uint32_t H, uint32_t ffn_exp, uint32_t gs,
                             uint32_t g_bits, uint32_t u_bits,
                             uint32_t num_cores, uint32_t max_slice_n,
                             uint32_t& out_tn, uint32_t& out_peak,
                             uint16_t g_sym_zp = 0, uint16_t u_sym_zp = 0,
                             GluAct glu_act = GluAct::Silu,
                             bool has_gb = false, bool has_ub = false) {
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(ffn_exp, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);
    const uint32_t max_p0 = std::max(plane0_k_bytes(H, g_bits), plane0_k_bytes(H, u_bits));
    const uint32_t max_p1 = std::max(plane1_k_bytes(H, g_bits), plane1_k_bytes(H, u_bits));
    const bool needs_u8q = (max_p1 > 0u) ||
                           is_mxfp4_weight(g_bits, g_sym_zp) ||
                           is_mxfp4_weight(u_bits, u_sym_zp);
    const uint32_t ng = H / gs;
    const uint32_t sw_slabs = glu_transposed_slabs(glu_act);

    const bool allow_tn512 = !std::getenv("CV84X6_MOE_NO_CB_TN512") ||
                             std::getenv("CV84X6_MOE_NO_CB_TN512")[0] == '0';
    auto try_tn = [&](uint32_t tn) -> bool {
        if (tn == 0 || tn > max_n || (tn % kNpuNum) != 0) return false;
        if (tn > 256u && !allow_tn512) return false;
        if (max_slice_n > 0 && (max_slice_n % tn) != 0) return false;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if ((n_len[c] % tn) != 0) return false;
        }
        uint32_t cur = 0;
        cur += 2u * lmem_bytes(kCbRows, H, TiuPrec::Bf16);                 // x[2]
        cur += 2u * lmem_bytes(tn, max_p0, TiuPrec::Int8);                 // w[2]
        if (max_p1 > 0) {
            cur += 2u * lmem_bytes(tn, max_p1, TiuPrec::Int8);
        }
        if (needs_u8q) {
            cur += lmem_bytes(tn, H, TiuPrec::Int8);
        }
        cur += 2u * align64(div_up(tn, kNpuNum) * ng * 4u);                // q[2]
        uint32_t sw_one = align64(div_up(tn, kNpuNum) * f32_eu_stride(kCbRows) * 4u);
        cur += std::max(lmem_bytes(tn, H, TiuPrec::Bf16), sw_slabs * sw_one); // dq / glu
        cur += 2u * lmem_bytes(tn, kCbRows, TiuPrec::Bf16);               // gate_bf, up_bf
        cur += 2u * lmem_bytes(kCbRows, tn, TiuPrec::Bf16);               // y_out[2]
        if (has_gb) cur += 2u * lmem_bytes(tn, 1u, TiuPrec::Fp32);         // gb[2]
        if (has_ub) cur += lmem_bytes(tn, 1u, TiuPrec::Fp32);              // ub
        if (cur <= kLaneSize) {
            out_tn = tn;
            out_peak = cur;
            return true;
        }
        return false;
    };
    const uint32_t exact_g = (max_slice_n > 0) ? gcd_u32(max_slice_n, max_n) : max_n;
    for (uint32_t div = 1u; div <= 8u; ++div) {
        if ((exact_g % div) == 0 && (exact_g / div) <= 512u && try_tn(exact_g / div)) return true;
    }
    for (uint32_t cand : {512u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
        if (try_tn(std::min(cand, max_n))) return true;
    }
    return false;
}

bool try_plan_cb_down_lmem(uint32_t ffn_exp, uint32_t H, uint32_t gs,
                           uint32_t d_bits, uint32_t num_cores, uint32_t max_slice_n,
                           uint32_t& out_tn, uint32_t& out_peak, uint16_t d_sym_zp = 0,
                           bool has_db = false) {
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(H, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);
    const uint32_t p0 = plane0_k_bytes(ffn_exp, d_bits);
    const uint32_t p1 = plane1_k_bytes(ffn_exp, d_bits);
    const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(d_bits, d_sym_zp);
    const uint32_t ng = ffn_exp / gs;

    const bool allow_tn512 = !std::getenv("CV84X6_MOE_NO_CB_TN512") ||
                             std::getenv("CV84X6_MOE_NO_CB_TN512")[0] == '0';
    auto try_tn = [&](uint32_t tn) -> bool {
        if (tn == 0 || tn > max_n || (tn % kNpuNum) != 0) return false;
        if (tn > 256u && !allow_tn512) return false;
        if (max_slice_n > 0 && (max_slice_n % tn) != 0) return false;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if ((n_len[c] % tn) != 0) return false;
        }
        uint32_t cur = 0;
        cur += 2u * lmem_bytes(kCbRows, ffn_exp, TiuPrec::Bf16);           // x[2]
        cur += 2u * lmem_bytes(tn, p0, TiuPrec::Int8);                     // w[2]
        if (p1 > 0) {
            cur += 2u * lmem_bytes(tn, p1, TiuPrec::Int8);
        }
        if (needs_u8q) {
            cur += lmem_bytes(tn, ffn_exp, TiuPrec::Int8);
        }
        cur += 2u * align64(div_up(tn, kNpuNum) * ng * 4u);                // q[2]
        cur += lmem_bytes(tn, ffn_exp, TiuPrec::Bf16);                     // dq
        cur += lmem_bytes(tn, kCbRows, TiuPrec::Bf16);                    // y_t
        if (has_db) {
            cur += lmem_bytes(tn, kCbRows, TiuPrec::Fp32);                // yt_f32
            cur += 2u * lmem_bytes(tn, 1u, TiuPrec::Fp32);                // db[2]
        }
        cur += 2u * lmem_bytes(kCbRows, tn, TiuPrec::Bf16);               // y_out[2]
        if (cur <= kLaneSize) {
            out_tn = tn;
            out_peak = cur;
            return true;
        }
        return false;
    };
    const uint32_t exact_g = (max_slice_n > 0) ? gcd_u32(max_slice_n, max_n) : max_n;
    for (uint32_t div = 1u; div <= 8u; ++div) {
        if ((exact_g % div) == 0 && (exact_g / div) <= 512u && try_tn(exact_g / div)) return true;
    }
    for (uint32_t cand : {512u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
        if (try_tn(std::min(cand, max_n))) return true;
    }
    return false;
}

struct CbBdcBlock {
    std::vector<uint8_t> bytes;
    std::vector<uint32_t> cmd_offs;
    size_t storage_bytes() const {
        return bytes.capacity() + sizeof(uint32_t) * cmd_offs.capacity();
    }
};

struct CbSwigluMicroKey {
    uint32_t H = 0, ffn_exp = 0, gs = 0, g_bits = 0, u_bits = 0, tn = 0;
    uint16_t g_sym_zp = 0, u_sym_zp = 0;
    uint32_t g_lm_slice = 0, u_lm_slice = 0;
    uint8_t glu_act = 0;
    uint8_t has_gb = 0, has_ub = 0;
    uint32_t glu_alpha_bits = 0, glu_limit_bits = 0;
    bool operator==(const CbSwigluMicroKey& o) const {
        return H == o.H && ffn_exp == o.ffn_exp && gs == o.gs &&
               g_bits == o.g_bits && u_bits == o.u_bits && tn == o.tn &&
               g_sym_zp == o.g_sym_zp && u_sym_zp == o.u_sym_zp &&
               g_lm_slice == o.g_lm_slice && u_lm_slice == o.u_lm_slice &&
               glu_act == o.glu_act && has_gb == o.has_gb && has_ub == o.has_ub &&
               glu_alpha_bits == o.glu_alpha_bits && glu_limit_bits == o.glu_limit_bits;
    }
};
struct CbSwigluMicroKeyHash {
    size_t operator()(const CbSwigluMicroKey& k) const noexcept {
        uint64_t h = k.H * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.ffn_exp); mix(k.gs); mix(k.g_bits); mix(k.u_bits); mix(k.tn);
        mix((static_cast<uint64_t>(k.g_sym_zp) << 16) | k.u_sym_zp);
        mix((static_cast<uint64_t>(k.g_lm_slice) << 32) | k.u_lm_slice);
        mix(static_cast<uint64_t>(k.glu_act) | (static_cast<uint64_t>(k.has_gb) << 8) |
            (static_cast<uint64_t>(k.has_ub) << 16));
        mix((static_cast<uint64_t>(k.glu_alpha_bits) << 32) | k.glu_limit_bits);
        return static_cast<size_t>(h);
    }
};

struct CbSwigluMicroSet {
    uint32_t x_addr[2]{};
    CbBdcBlock phase_a[kCbRows][2];    // [tm-1][x_buf]
    CbBdcBlock phase_b[kCbRows][2][2]; // [tm-1][x_buf][oslot]
    std::array<uint8_t, DmaTensorDesc::kSize> dma_x[kCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_y[kCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_gw_p0{}, dma_gw_p1{}, dma_gq{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_uw_p0{}, dma_uw_p1{}, dma_uq{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_gb[2]{}, dma_ub{};
};

std::shared_ptr<const CbSwigluMicroSet> get_or_build_cb_swiglu_micro(const CbSwigluMicroKey& key) {
    static detail::BoundedCache<CbSwigluMicroKey, CbSwigluMicroSet, CbSwigluMicroKeyHash> cache(32, 8u << 20);
    if (auto hit = cache.find(key)) return hit;
    auto ms = std::make_unique<CbSwigluMicroSet>();
    const uint32_t H = key.H, ffn_exp = key.ffn_exp, gs = key.gs;
    const uint32_t g_bits = key.g_bits, u_bits = key.u_bits, tn = key.tn;
    const uint32_t ng = H / gs;
    const uint32_t g_p0 = plane0_k_bytes(H, g_bits);
    const uint32_t g_p1 = plane1_k_bytes(H, g_bits);
    const uint32_t u_p0 = plane0_k_bytes(H, u_bits);
    const uint32_t u_p1 = plane1_k_bytes(H, u_bits);
    const uint32_t max_p0 = std::max(g_p0, u_p0);
    const uint32_t max_p1 = std::max(g_p1, u_p1);

    uint32_t cur = 0;
    const uint32_t x_one = lmem_bytes(kCbRows, H, TiuPrec::Bf16);
    const uint32_t x_addr[2] = {cur, cur + x_one}; cur += 2u * x_one;
    std::copy_n(x_addr, 2, ms->x_addr);
    const uint32_t w_one = lmem_bytes(tn, max_p0, TiuPrec::Int8);
    const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
    uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
    if (max_p1 > 0) {
        uint32_t h1 = lmem_bytes(tn, max_p1, TiuPrec::Int8);
        whi_addr[0] = cur; cur += h1;
        whi_addr[1] = cur; cur += h1;
    }
    if (max_p1 > 0 || is_mxfp4_weight(g_bits, key.g_sym_zp) || is_mxfp4_weight(u_bits, key.u_sym_zp)) {
        u8q_addr = cur; cur += lmem_bytes(tn, H, TiuPrec::Int8);
    }
    const uint32_t q_one = align64(div_up(tn, kNpuNum) * ng * 4u);
    const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
    const uint32_t sw_one = align64(div_up(tn, kNpuNum) * f32_eu_stride(kCbRows) * 4u);
    const uint32_t sw_slabs = glu_transposed_slabs(static_cast<GluAct>(key.glu_act));
    const uint32_t dq_sw = cur; cur += std::max(lmem_bytes(tn, H, TiuPrec::Bf16), sw_slabs * sw_one);
    const uint32_t yt_one = lmem_bytes(tn, kCbRows, TiuPrec::Bf16);
    const uint32_t gate_bf = cur; cur += yt_one;
    const uint32_t up_bf = cur;   cur += yt_one;
    const uint32_t y_one = lmem_bytes(kCbRows, tn, TiuPrec::Bf16);
    const uint32_t y_out[2] = {cur, cur + y_one}; cur += 2u * y_one;
    uint32_t gb_addr[2] = {0, 0}, ub_addr = 0;
    const uint32_t b_col = lmem_bytes(tn, 1u, TiuPrec::Fp32);
    if (key.has_gb) { gb_addr[0] = cur; cur += b_col; gb_addr[1] = cur; cur += b_col; }
    if (key.has_ub) { ub_addr = cur; cur += b_col; }
    if (cur > kLaneSize) throw std::logic_error("cross-bucket LMEM overflow");

    ms->dma_gw_p0 = (key.g_lm_slice
                         ? make_s2l_2d_lane_major(tn, key.g_lm_slice, g_p0, 0, 0, w_addr[0])
                         : make_s2l_2d(tn, g_p0, g_p0, DmaFormat::Int8, 0, 0, w_addr[0])).encode();
    if (g_p1 > 0) {
        ms->dma_gw_p1 = ((key.g_lm_slice && (g_p1 % kEuBytes) == 0)
                             ? make_s2l_2d_lane_major(tn, key.g_lm_slice, g_p1, 0, 0, whi_addr[0])
                             : make_s2l_2d(tn, g_p1, g_p1, DmaFormat::Int8, 0, 0, whi_addr[0])).encode();
    }
    ms->dma_gq = (key.g_lm_slice
                      ? make_s2l_scale_zp_lane_major(tn, key.g_lm_slice, ng, 0, 0, q_addr[0], key.g_sym_zp)
                      : make_s2l_scale_zp(tn, ng, ng, 0, 0, 0, 0, q_addr[0], key.g_sym_zp)).encode();
    ms->dma_uw_p0 = (key.u_lm_slice
                         ? make_s2l_2d_lane_major(tn, key.u_lm_slice, u_p0, 0, 0, w_addr[1])
                         : make_s2l_2d(tn, u_p0, u_p0, DmaFormat::Int8, 0, 0, w_addr[1])).encode();
    if (u_p1 > 0) {
        ms->dma_uw_p1 = ((key.u_lm_slice && (u_p1 % kEuBytes) == 0)
                             ? make_s2l_2d_lane_major(tn, key.u_lm_slice, u_p1, 0, 0, whi_addr[1])
                             : make_s2l_2d(tn, u_p1, u_p1, DmaFormat::Int8, 0, 0, whi_addr[1])).encode();
    }
    ms->dma_uq = (key.u_lm_slice
                      ? make_s2l_scale_zp_lane_major(tn, key.u_lm_slice, ng, 0, 0, q_addr[1], key.u_sym_zp)
                      : make_s2l_scale_zp(tn, ng, ng, 0, 0, 0, 0, q_addr[1], key.u_sym_zp)).encode();
    if (key.has_gb) {
        ms->dma_gb[0] = make_s2l_2d(tn, 1u, 1u, DmaFormat::Fp32, 0, 0, gb_addr[0]).encode();
        ms->dma_gb[1] = make_s2l_2d(tn, 1u, 1u, DmaFormat::Fp32, 0, 0, gb_addr[1]).encode();
    }
    if (key.has_ub) {
        ms->dma_ub = make_s2l_2d(tn, 1u, 1u, DmaFormat::Fp32, 0, 0, ub_addr).encode();
    }

    const GluAct act_enum = static_cast<GluAct>(key.glu_act);
    const float g_alpha = (act_enum == GluAct::SwigluOai) ? bits_to_f32(key.glu_alpha_bits) : 1.702f;
    const float g_limit = (act_enum == GluAct::SwigluOai) ? bits_to_f32(key.glu_limit_bits) : 7.0f;

    for (uint32_t tm = 1u; tm <= kCbRows; ++tm) {
        for (uint32_t xb = 0u; xb < 2u; ++xb) {
            ms->dma_x[tm - 1u][xb] = make_s2l_2d(tm, H, H, DmaFormat::Bf16, 0, 0, x_addr[xb]).encode();
            ms->dma_y[tm - 1u][xb] = make_l2s_2d(tm, tn, ffn_exp, DmaFormat::Bf16, y_out[xb], 0, 0).encode();

            CoreCmdStream ca(0);
            ca.set_record_cmd_offsets(true);
            emit_dequant_weight_tile_lmem(ca, tn, H, gs, g_bits, false,
                                          w_addr[0], whi_addr[0], u8q_addr, q_addr[0], dq_sw, key.g_sym_zp);
            ca.emit_mm2(make_mm2_nt(tn, H, tm, dq_sw, x_addr[xb], gate_bf, false, TiuPrec::Bf16));
            ms->phase_a[tm - 1u][xb].bytes = ca.bdc_bytes();
            ms->phase_a[tm - 1u][xb].cmd_offs = ca.bdc_cmd_offsets();

            for (uint32_t os = 0u; os < 2u; ++os) {
                CoreCmdStream cb(0);
                cb.set_record_cmd_offsets(true);
                emit_dequant_weight_tile_lmem(cb, tn, H, gs, u_bits, false,
                                              w_addr[1], whi_addr[1], u8q_addr, q_addr[1], dq_sw, key.u_sym_zp);
                cb.emit_mm2(make_mm2_nt(tn, H, tm, dq_sw, x_addr[xb], up_bf, false, TiuPrec::Bf16));
                emit_lmem_swiglu_transposed(cb, tn, tm, gate_bf, up_bf, dq_sw, sw_one, y_out[os],
                                            act_enum, g_alpha, g_limit,
                                            key.has_gb ? gb_addr[os] : 0u,
                                            key.has_ub ? ub_addr : 0u);
                ms->phase_b[tm - 1u][xb][os].bytes = cb.bdc_bytes();
                ms->phase_b[tm - 1u][xb][os].cmd_offs = cb.bdc_cmd_offsets();
            }
        }
    }

    size_t bytes = sizeof(*ms);
    for (uint32_t m = 0; m < kCbRows; ++m) {
        for (uint32_t x = 0; x < 2; ++x) {
            bytes += ms->phase_a[m][x].storage_bytes();
            for (auto& block : ms->phase_b[m][x]) bytes += block.storage_bytes();
        }
    }
    return cache.insert(key, std::move(ms), bytes);
}

struct CbDownMicroKey {
    uint32_t K = 0, H = 0, gs = 0, d_bits = 0, tn = 0;
    uint16_t d_sym_zp = 0;
    uint32_t d_lm_slice = 0;
    uint8_t has_db = 0;
    bool operator==(const CbDownMicroKey& o) const {
        return K == o.K && H == o.H && gs == o.gs && d_bits == o.d_bits && tn == o.tn &&
               d_sym_zp == o.d_sym_zp && d_lm_slice == o.d_lm_slice && has_db == o.has_db;
    }
};
struct CbDownMicroKeyHash {
    size_t operator()(const CbDownMicroKey& k) const noexcept {
        uint64_t h = k.K * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.H); mix(k.gs); mix(k.d_bits); mix(k.tn); mix(k.d_sym_zp); mix(k.d_lm_slice); mix(k.has_db);
        return static_cast<size_t>(h);
    }
};

struct CbDownMicroSet {
    CbBdcBlock bdc_down[kCbRows][2][2]; // [tm-1][x_buf][w_buf]
    std::array<uint8_t, DmaTensorDesc::kSize> dma_x[kCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_y[kCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_w_p0[2]{}, dma_w_p1[2]{}, dma_q[2]{}, dma_db[2]{};
};

std::shared_ptr<const CbDownMicroSet> get_or_build_cb_down_micro(const CbDownMicroKey& key) {
    static detail::BoundedCache<CbDownMicroKey, CbDownMicroSet, CbDownMicroKeyHash> cache(32, 8u << 20);
    if (auto hit = cache.find(key)) return hit;
    auto ms = std::make_unique<CbDownMicroSet>();
    const uint32_t K = key.K, H = key.H, gs = key.gs, d_bits = key.d_bits, tn = key.tn;
    const uint32_t ng = K / gs;
    const uint32_t p0 = plane0_k_bytes(K, d_bits);
    const uint32_t p1 = plane1_k_bytes(K, d_bits);

    uint32_t cur = 0;
    const uint32_t x_one = lmem_bytes(kCbRows, K, TiuPrec::Bf16);
    const uint32_t x_addr[2] = {cur, cur + x_one}; cur += 2u * x_one;
    const uint32_t w_one = lmem_bytes(tn, p0, TiuPrec::Int8);
    const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
    uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
    if (p1 > 0) {
        uint32_t h1 = lmem_bytes(tn, p1, TiuPrec::Int8);
        whi_addr[0] = cur; cur += h1;
        whi_addr[1] = cur; cur += h1;
    }
    if (p1 > 0 || is_mxfp4_weight(d_bits, key.d_sym_zp)) {
        u8q_addr = cur; cur += lmem_bytes(tn, K, TiuPrec::Int8);
    }
    const uint32_t q_one = align64(div_up(tn, kNpuNum) * ng * 4u);
    const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
    const uint32_t dq_addr = cur; cur += lmem_bytes(tn, K, TiuPrec::Bf16);
    const uint32_t yt_addr = cur; cur += lmem_bytes(tn, kCbRows, TiuPrec::Bf16);
    uint32_t yt_f32 = 0, db_addr[2] = {0, 0};
    if (key.has_db) {
        yt_f32 = cur; cur += lmem_bytes(tn, kCbRows, TiuPrec::Fp32);
        const uint32_t db_one = lmem_bytes(tn, 1u, TiuPrec::Fp32);
        db_addr[0] = cur; cur += db_one;
        db_addr[1] = cur; cur += db_one;
    }
    const uint32_t y_one = lmem_bytes(kCbRows, tn, TiuPrec::Bf16);
    if (cur + 2u * y_one > kLaneSize) throw std::logic_error("cross-bucket LMEM overflow");
    const uint32_t y_out[2] = {cur, cur + y_one};

    for (uint32_t b = 0u; b < 2u; ++b) {
        ms->dma_w_p0[b] = (key.d_lm_slice
                               ? make_s2l_2d_lane_major(tn, key.d_lm_slice, p0, 0, 0, w_addr[b])
                               : make_s2l_2d(tn, p0, p0, DmaFormat::Int8, 0, 0, w_addr[b])).encode();
        if (p1 > 0) {
            ms->dma_w_p1[b] = ((key.d_lm_slice && (p1 % kEuBytes) == 0)
                                   ? make_s2l_2d_lane_major(tn, key.d_lm_slice, p1, 0, 0, whi_addr[b])
                                   : make_s2l_2d(tn, p1, p1, DmaFormat::Int8, 0, 0, whi_addr[b])).encode();
        }
        ms->dma_q[b] = (key.d_lm_slice
                            ? make_s2l_scale_zp_lane_major(tn, key.d_lm_slice, ng, 0, 0, q_addr[b], key.d_sym_zp)
                            : make_s2l_scale_zp(tn, ng, ng, 0, 0, 0, 0, q_addr[b], key.d_sym_zp)).encode();
        if (key.has_db) {
            ms->dma_db[b] = make_s2l_2d(tn, 1u, 1u, DmaFormat::Fp32, 0, 0, db_addr[b]).encode();
        }
    }

    for (uint32_t tm = 1u; tm <= kCbRows; ++tm) {
        for (uint32_t xb = 0u; xb < 2u; ++xb) {
            ms->dma_x[tm - 1u][xb] = make_s2l_2d(tm, K, K, DmaFormat::Bf16, 0, 0, x_addr[xb]).encode();
            ms->dma_y[tm - 1u][xb] = make_l2s_2d(tm, tn, H, DmaFormat::Bf16, y_out[xb], 0, 0).encode();
            for (uint32_t wb = 0u; wb < 2u; ++wb) {
                CoreCmdStream cd(0);
                cd.set_record_cmd_offsets(true);
                emit_dequant_weight_tile_lmem(cd, tn, K, gs, d_bits, false,
                                              w_addr[wb], whi_addr[wb], u8q_addr, q_addr[wb], dq_addr, key.d_sym_zp);
                if (key.has_db) {
                    cd.emit_mm2(make_mm2_nt(tn, K, tm, dq_addr, x_addr[xb], yt_f32, false, TiuPrec::Fp32));
                    if (tm == 1u) {
                        emit_ar_bin(cd, ArEuType::Add, TiuPrec::Fp32, tn, 1u, yt_f32, yt_f32, db_addr[wb]);
                    } else {
                        emit_ar_bcast_w(cd, ArEuType::Add, TiuPrec::Fp32, tn, tm, yt_f32, yt_f32, db_addr[wb]);
                    }
                    emit_ar_cast(cd, TiuPrec::Bf16, TiuPrec::Fp32, tn, tm, yt_addr, yt_f32);
                } else {
                    cd.emit_mm2(make_mm2_nt(tn, K, tm, dq_addr, x_addr[xb], yt_addr, false, TiuPrec::Bf16));
                }
                cd.emit_cw_bc(make_wc_ts_2d(tm, tn, yt_addr, y_out[wb]));
                ms->bdc_down[tm - 1u][xb][wb].bytes = cd.bdc_bytes();
                ms->bdc_down[tm - 1u][xb][wb].cmd_offs = cd.bdc_cmd_offsets();
            }
        }
    }

    size_t bytes = sizeof(*ms);
    for (uint32_t m = 0; m < kCbRows; ++m) {
        for (uint32_t x = 0; x < 2; ++x) {
            for (auto& block : ms->bdc_down[m][x]) bytes += block.storage_bytes();
        }
    }
    return cache.insert(key, std::move(ms), bytes);
}

void emit_cb_small_buckets_swiglu_core(CoreCmdStream& st,
                                       uint32_t c,
                                       uint32_t num_cores,
                                       const MoeFfnPrefillConfig& cfg,
                                       const std::vector<MoeExpertBucket>& small_bks,
                                       uint32_t chosen_tn,
                                       const CbSwigluMicroSet& ms) {
    if (small_bks.empty()) return;
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(cfg.ffn_exp_size, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t n_base = n_start[c];
    const uint32_t my_n = n_len[c];
    if (my_n == 0) return;

    const uint32_t H = cfg.hidden_size;
    const uint32_t ng = H / cfg.group_size;
    const uint32_t g_p0 = plane0_k_bytes(H, cfg.gate_bits);
    const uint32_t g_p1 = plane1_k_bytes(H, cfg.gate_bits);
    const uint32_t u_p0 = plane0_k_bytes(H, cfg.up_bits);
    const uint32_t u_p1 = plane1_k_bytes(H, cfg.up_bits);

    struct Job {
        uint32_t bk_idx;
        uint32_t n_abs;
        bool is_first_of_bk;
    };
    const uint32_t tiles_per_bk = my_n / chosen_tn;
    std::vector<Job> jobs;
    jobs.reserve(small_bks.size() * tiles_per_bk);
    for (uint32_t bi = 0; bi < small_bks.size(); ++bi) {
        for (uint32_t ln = 0; ln < my_n; ln += chosen_tn) {
            jobs.push_back(Job{bi, n_base + ln, ln == 0});
        }
    }

    std::array<uint8_t, DmaTensorDesc::kSize> dma_tmp{};
    auto load_x = [&](uint32_t bi) {
        const auto& bk = small_bks[bi];
        if (cfg.direct_gather) {
            st.emit_dma_gather(detail::indexed_bf16_rows(bk.count, H, cfg.M, cfg.tag_act, cfg.offset_norm_x,
                cfg.offset_gather_tok + uint64_t(bk.row_offset) * 4, ms.x_addr[bi & 1u]));
            return;
        }
        dma_tmp = ms.dma_x[bk.count - 1u][bi & 1u];
        patch_dma_addr64(dma_tmp.data(), false,
                         make_tagged_addr(cfg.tag_act,
                                          cfg.offset_packed_in + static_cast<uint64_t>(bk.row_offset) * H * 2ULL));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
    };
    auto load_half = [&](const Job& jb, bool is_up, uint32_t gb_slot) {
        const uint64_t e = small_bks[jb.bk_idx].expert_id;
        const uint32_t p0 = is_up ? u_p0 : g_p0;
        const uint32_t p1 = is_up ? u_p1 : g_p1;
        const uint16_t sym_zp = is_up ? cfg.up_sym_zp : cfg.gate_sym_zp;
        const uint64_t q_eb = (sym_zp != 0) ? 2ULL : 4ULL;
        const auto& sl = is_up ? cfg.up_sliced : cfg.gate_sliced;
        uint64_t w0_addr = 0, w1_addr = 0, q_addr = 0;
        if (sl.enabled()) {
            const uint32_t s_id = jb.n_abs / sl.slice_n;
            const uint32_t ln_in = jb.n_abs % sl.slice_n;
            const uint64_t row_off = sl.lane_major ? static_cast<uint64_t>(ln_in / kNpuNum)
                                                   : static_cast<uint64_t>(ln_in);
            const uint64_t w1_row_off = (sl.lane_major && (p1 % kEuBytes) == 0)
                                            ? static_cast<uint64_t>(ln_in / kNpuNum)
                                            : static_cast<uint64_t>(ln_in);
            w0_addr = sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride +
                      e * sl.w0_exp_stride + row_off * p0;
            if (p1 > 0) {
                w1_addr = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                          e * sl.w1_exp_stride + w1_row_off * p1;
            }
            q_addr = sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride +
                     e * sl.q_exp_stride + row_off * ng * q_eb;
        } else {
            const uint64_t off_w = is_up ? (cfg.base_up_w + e * cfg.stride_up) : (cfg.base_gate_w + e * cfg.stride_gate);
            const uint64_t off_q = is_up ? (cfg.base_up_q + e * cfg.stride_up) : (cfg.base_gate_q + e * cfg.stride_gate);
            w0_addr = off_w + static_cast<uint64_t>(jb.n_abs) * p0;
            w1_addr = off_w + static_cast<uint64_t>(cfg.ffn_exp_size) * p0 + static_cast<uint64_t>(jb.n_abs) * p1;
            q_addr = off_q + static_cast<uint64_t>(jb.n_abs) * ng * q_eb;
        }
        dma_tmp = is_up ? ms.dma_uw_p0 : ms.dma_gw_p0;
        patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_weights, w0_addr));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        if (p1 > 0) {
            dma_tmp = is_up ? ms.dma_uw_p1 : ms.dma_gw_p1;
            patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_weights, w1_addr));
            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        }
        dma_tmp = is_up ? ms.dma_uq : ms.dma_gq;
        patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_weights, q_addr));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        if (!is_up && cfg.has_gate_exps_bias) {
            const uint64_t g_str = cfg.gate_exps_bias_stride
                                       ? cfg.gate_exps_bias_stride
                                       : static_cast<uint64_t>(cfg.ffn_exp_size) * 4ULL;
            dma_tmp = ms.dma_gb[gb_slot];
            patch_dma_addr64(dma_tmp.data(), false,
                             make_tagged_addr(cfg.tag_exps_bias,
                                              cfg.offset_gate_exps_bias + e * g_str + static_cast<uint64_t>(jb.n_abs) * 4ULL));
            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        } else if (is_up && cfg.has_up_exps_bias) {
            const uint64_t u_str = cfg.up_exps_bias_stride
                                       ? cfg.up_exps_bias_stride
                                       : static_cast<uint64_t>(cfg.ffn_exp_size) * 4ULL;
            dma_tmp = ms.dma_ub;
            patch_dma_addr64(dma_tmp.data(), false,
                             make_tagged_addr(cfg.tag_exps_bias,
                                              cfg.offset_up_exps_bias + e * u_str + static_cast<uint64_t>(jb.n_abs) * 4ULL));
            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        }
    };
    auto store_y = [&](const Job& jb, uint32_t slot) {
        const auto& bk = small_bks[jb.bk_idx];
        dma_tmp = ms.dma_y[bk.count - 1u][slot];
        patch_dma_addr64(dma_tmp.data(), true,
                         make_tagged_addr(cfg.tag_act,
                                          cfg.offset_packed_swiglu +
                                              (static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size + jb.n_abs) * 2ULL));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
    };

    // Prologue: load X(0) + W_gate(0)
    load_x(0);
    load_half(jobs[0], /*is_up=*/false, 0u);

    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto& jb = jobs[j];
        const uint32_t tm_idx = small_bks[jb.bk_idx].count - 1u;
        const uint32_t xb = jb.bk_idx & 1u;
        const uint32_t oslot = static_cast<uint32_t>(j & 1u);

        // Phase A: gate(j) || load W_up(j) + store y(j-1)
        st.parallel_begin();
        load_half(jb, /*is_up=*/true, 0u);
        if (j > 0) store_y(jobs[j - 1], static_cast<uint32_t>((j - 1) & 1u));
        const auto& ba = ms.phase_a[tm_idx][xb];
        st.emit_raw_bdc_block_dep(ba.bytes.data(), ba.bytes.size(), ba.cmd_offs);
        st.parallel_end();

        // Phase B: up(j) + SwiGLU + WcTs || load W_gate(j+1) (+ X(next_bk) if switching bucket!)
        st.parallel_begin();
        if (j + 1 < jobs.size()) {
            load_half(jobs[j + 1], /*is_up=*/false, static_cast<uint32_t>((j + 1) & 1u));
            if (jobs[j + 1].is_first_of_bk) {
                load_x(jobs[j + 1].bk_idx);
            }
        }
        const auto& bb = ms.phase_b[tm_idx][xb][oslot];
        st.emit_raw_bdc_block_dep(bb.bytes.data(), bb.bytes.size(), bb.cmd_offs);
        st.parallel_end();
    }
    store_y(jobs.back(), static_cast<uint32_t>((jobs.size() - 1) & 1u));
}

void emit_cb_small_buckets_down_core(CoreCmdStream& st,
                                     uint32_t c,
                                     uint32_t num_cores,
                                     const MoeFfnPrefillConfig& cfg,
                                     const std::vector<MoeExpertBucket>& small_bks,
                                     uint32_t chosen_tn,
                                     const CbDownMicroSet& ms) {
    if (small_bks.empty()) return;
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(cfg.hidden_size, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t n_base = n_start[c];
    const uint32_t my_n = n_len[c];
    if (my_n == 0) return;

    const uint32_t K = cfg.ffn_exp_size;
    const uint32_t H = cfg.hidden_size;
    const uint32_t ng = K / cfg.group_size;
    const uint32_t p0 = plane0_k_bytes(K, cfg.down_bits);
    const uint32_t p1 = plane1_k_bytes(K, cfg.down_bits);

    struct Job {
        uint32_t bk_idx;
        uint32_t n_abs;
        bool is_first_of_bk;
    };
    std::vector<Job> jobs;
    jobs.reserve(small_bks.size() * (my_n / chosen_tn));
    for (uint32_t bi = 0; bi < small_bks.size(); ++bi) {
        for (uint32_t ln = 0; ln < my_n; ln += chosen_tn) {
            jobs.push_back(Job{bi, n_base + ln, ln == 0});
        }
    }

    std::array<uint8_t, DmaTensorDesc::kSize> dma_tmp{};
    auto load_x = [&](uint32_t bi) {
        const auto& bk = small_bks[bi];
        dma_tmp = ms.dma_x[bk.count - 1u][bi & 1u];
        patch_dma_addr64(dma_tmp.data(), false,
                         make_tagged_addr(cfg.tag_act,
                                          cfg.offset_packed_swiglu + static_cast<uint64_t>(bk.row_offset) * K * 2ULL));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
    };
    auto load_w = [&](const Job& jb, uint32_t buf) {
        const uint64_t e = small_bks[jb.bk_idx].expert_id;
        const uint64_t q_eb = (cfg.down_sym_zp != 0) ? 2ULL : 4ULL;
        const auto& sl = cfg.down_sliced;
        uint64_t w0_addr = 0, w1_addr = 0, q_addr = 0;
        if (sl.enabled()) {
            const uint32_t s_id = jb.n_abs / sl.slice_n;
            const uint32_t ln_in = jb.n_abs % sl.slice_n;
            const uint64_t row_off = sl.lane_major ? static_cast<uint64_t>(ln_in / kNpuNum)
                                                   : static_cast<uint64_t>(ln_in);
            const uint64_t w1_row_off = (sl.lane_major && (p1 % kEuBytes) == 0)
                                            ? static_cast<uint64_t>(ln_in / kNpuNum)
                                            : static_cast<uint64_t>(ln_in);
            w0_addr = sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride +
                      e * sl.w0_exp_stride + row_off * p0;
            if (p1 > 0) {
                w1_addr = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                          e * sl.w1_exp_stride + w1_row_off * p1;
            }
            q_addr = sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride +
                     e * sl.q_exp_stride + row_off * ng * q_eb;
        } else {
            const uint64_t off_w = cfg.base_down_w + e * cfg.stride_down;
            const uint64_t off_q = cfg.base_down_q + e * cfg.stride_down;
            w0_addr = off_w + static_cast<uint64_t>(jb.n_abs) * p0;
            w1_addr = off_w + static_cast<uint64_t>(H) * p0 + static_cast<uint64_t>(jb.n_abs) * p1;
            q_addr = off_q + static_cast<uint64_t>(jb.n_abs) * ng * q_eb;
        }
        dma_tmp = ms.dma_w_p0[buf];
        patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_weights, w0_addr));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        if (p1 > 0) {
            dma_tmp = ms.dma_w_p1[buf];
            patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_weights, w1_addr));
            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        }
        dma_tmp = ms.dma_q[buf];
        patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_weights, q_addr));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        if (cfg.has_down_exps_bias) {
            dma_tmp = ms.dma_db[buf];
            patch_dma_addr64(dma_tmp.data(), false,
                             make_tagged_addr(cfg.tag_exps_bias,
                                              cfg.offset_down_exps_bias +
                                                  e * static_cast<uint64_t>(H) * 4ULL +
                                                  static_cast<uint64_t>(jb.n_abs) * 4ULL));
            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
        }
    };
    auto store_y = [&](const Job& jb, uint32_t slot) {
        const auto& bk = small_bks[jb.bk_idx];
        dma_tmp = ms.dma_y[bk.count - 1u][slot];
        patch_dma_addr64(dma_tmp.data(), true,
                         make_tagged_addr(cfg.tag_act,
                                          cfg.offset_packed_out +
                                              (static_cast<uint64_t>(bk.row_offset) * H + jb.n_abs) * 2ULL));
        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
    };

    load_x(0);
    load_w(jobs[0], 0);
    for (size_t j = 0; j < jobs.size(); ++j) {
        const auto& jb = jobs[j];
        const uint32_t tm_idx = small_bks[jb.bk_idx].count - 1u;
        const uint32_t xb = jb.bk_idx & 1u;
        const uint32_t buf = static_cast<uint32_t>(j & 1u);

        st.parallel_begin();
        if (j + 1 < jobs.size()) {
            load_w(jobs[j + 1], static_cast<uint32_t>((j + 1) & 1u));
            if (jobs[j + 1].is_first_of_bk) {
                load_x(jobs[j + 1].bk_idx);
            }
        }
        if (j > 0) {
            store_y(jobs[j - 1], static_cast<uint32_t>((j - 1) & 1u));
        }
        const auto& bd = ms.bdc_down[tm_idx][xb][buf];
        st.emit_raw_bdc_block_dep(bd.bytes.data(), bd.bytes.size(), bd.cmd_offs);
        st.parallel_end();
    }
    store_y(jobs.back(), static_cast<uint32_t>((jobs.size() - 1) & 1u));
}

} // namespace

void estimate_moe_ffn_prefill_bytes(const MoeFfnPrefillConfig& cfg,
                                    const MoeRouteResult& route,
                                    std::array<size_t, kCoreNum>& out_bdc_cap,
                                    std::array<size_t, kCoreNum>& out_gdma_cap,
                                    uint32_t num_cores) {
    if (!CoreTopology::is_supported_width(num_cores)) {
        throw std::invalid_argument("estimate_moe_ffn_prefill_bytes: unsupported num_cores");
    }
    out_bdc_cap.fill(0u);
    out_gdma_cap.fill(0u);
    const uint32_t H = cfg.hidden_size;
    const uint32_t P = cfg.M * route.top_k;
    const size_t b_beg = std::min<size_t>(cfg.bucket_begin, route.buckets.size());
    const size_t b_end = std::min<size_t>(cfg.bucket_end, route.buckets.size());

    uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
    partition_cores(P, num_cores, p_start, p_len, false);
    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_cores(cfg.M, num_cores, m_start, m_len, false);

    const bool sw_sliced = cfg.gate_sliced.enabled() && cfg.up_sliced.enabled();
    const bool dn_sliced = cfg.down_sliced.enabled();
    const uint32_t sw_slice_lim = sw_sliced ? gcd_u32(cfg.gate_sliced.slice_n, cfg.up_sliced.slice_n) : 0u;
    const uint32_t dn_slice_lim = dn_sliced ? cfg.down_sliced.slice_n : 0u;
    const uint32_t sw_grp_n = sw_sliced ? (num_cores * sw_slice_lim) : cfg.ffn_exp_size;
    const uint32_t sw_n_grps = cfg.ffn_exp_size / sw_grp_n;
    const uint32_t dn_grp_n = dn_sliced ? (num_cores * dn_slice_lim) : H;
    const uint32_t dn_n_grps = H / dn_grp_n;

    uint32_t cb_sw_tn = 0, cb_sw_pk = 0, cb_dn_tn = 0, cb_dn_pk = 0;
    const bool use_cb_sw = cfg.cross_bucket_zero_bubble &&
                           try_plan_cb_swiglu_lmem(H, cfg.ffn_exp_size, cfg.group_size,
                                                   cfg.gate_bits, cfg.up_bits, num_cores, sw_slice_lim,
                                                   cb_sw_tn, cb_sw_pk, cfg.gate_sym_zp, cfg.up_sym_zp,
                                                   cfg.glu_act, cfg.has_gate_exps_bias, cfg.has_up_exps_bias);
    const bool use_cb_dn = cfg.cross_bucket_zero_bubble &&
                           try_plan_cb_down_lmem(cfg.ffn_exp_size, H, cfg.group_size,
                                                 cfg.down_bits, num_cores, dn_slice_lim,
                                                 cb_dn_tn, cb_dn_pk, cfg.down_sym_zp,
                                                 cfg.has_down_exps_bias);

    const uint32_t g_lm_s = (sw_sliced && cfg.gate_sliced.lane_major) ? cfg.gate_sliced.slice_n : 0u;
    const uint32_t u_lm_s = (sw_sliced && cfg.up_sliced.lane_major) ? cfg.up_sliced.slice_n : 0u;
    const uint32_t d_lm_s = (dn_sliced && cfg.down_sliced.lane_major) ? cfg.down_sliced.slice_n : 0u;
    const uint8_t glu_act_u8 = static_cast<uint8_t>(cfg.glu_act);
    const uint8_t sw_bias_flags = (cfg.has_gate_exps_bias ? uint8_t{1} : uint8_t{0}) |
                                  (cfg.has_up_exps_bias ? uint8_t{2} : uint8_t{0});
    const uint8_t dn_bias_flags = cfg.has_down_exps_bias ? uint8_t{4} : uint8_t{0};
    const uint32_t glu_a_bits = (cfg.glu_act == GluAct::SwigluOai) ? f32_bits(cfg.glu_alpha) : 0u;
    const uint32_t glu_l_bits = (cfg.glu_act == GluAct::SwigluOai) ? f32_bits(cfg.glu_limit) : 0u;
    std::vector<BucketTplKey> need_keys;
    need_keys.reserve((b_end - b_beg) * 2u + 2u);
    for (size_t bi = b_beg; bi < b_end; ++bi) {
        const auto& bk = route.buckets[bi];
        if (!(bk.count <= kCbRows && use_cb_sw && use_cb_dn)) {
            need_keys.push_back(BucketTplKey{0, sw_sliced ? uint8_t{1} : uint8_t{0}, num_cores,
                                             bk.count, H, sw_grp_n, cfg.ffn_exp_size, cfg.group_size,
                                             cfg.gate_bits, cfg.up_bits, cfg.gate_sym_zp, cfg.up_sym_zp,
                                             cfg.direct_gather ? cfg.M : 0u, g_lm_s, u_lm_s, glu_act_u8,
                                             sw_bias_flags, glu_a_bits, glu_l_bits});
            need_keys.push_back(BucketTplKey{1, dn_sliced ? uint8_t{1} : uint8_t{0}, num_cores,
                                             bk.count, cfg.ffn_exp_size, dn_grp_n, H, cfg.group_size,
                                             cfg.down_bits, 0, cfg.down_sym_zp, 0, 0u, d_lm_s, 0u, 0,
                                             dn_bias_flags, 0u, 0u});
        }
    }
    if (cfg.has_shared_expert && cfg.emit_shared_expert) {
        need_keys.push_back(BucketTplKey{0, 0, num_cores, cfg.M, H, cfg.ffn_shexp_size, cfg.ffn_shexp_size,
                                         cfg.group_size, cfg.shexp_gate_bits, cfg.shexp_up_bits,
                                         cfg.shexp_gate_sym_zp, cfg.shexp_up_sym_zp, 0u, 0u, 0u, glu_act_u8,
                                         0u, glu_a_bits, glu_l_bits});
        need_keys.push_back(BucketTplKey{1, 0, num_cores, cfg.M, cfg.ffn_shexp_size, H, H,
                                         cfg.group_size, cfg.shexp_down_bits, 0, cfg.shexp_down_sym_zp, 0, 0u, 0u, 0u, 0,
                                         0u, 0u, 0u});
    }
    const auto templates = resolve_bucket_templates(need_keys);

    const uint32_t s4_ntiles = cfg.vectorize_scatter_64lane ? 1u : div_up(H, 2048u);
    const size_t sw_tiles_est = div_up(div_up(cfg.ffn_exp_size, num_cores), std::max<uint32_t>(16u, cb_sw_tn));
    const size_t dn_tiles_est = div_up(div_up(H, num_cores), std::max<uint32_t>(16u, cb_dn_tn));

    for (uint32_t c = 0; c < num_cores; ++c) {
        size_t eb = 8192u;
        size_t eg = 8192u;
        if (cfg.emit_stage1_gather && !cfg.direct_gather) {
            eg += static_cast<size_t>(p_len[c]) * 128u + 4096u;
        }
        if (cfg.emit_stage4_scatter) {
            eb += static_cast<size_t>(m_len[c]) * s4_ntiles * (route.top_k * 4u + 10u) * 64u;
            eg += static_cast<size_t>(m_len[c]) * s4_ntiles * (route.top_k + 6u) * 96u;
        }
        size_t tpl = 0;
        for (size_t bi = b_beg; bi < b_end; ++bi) {
            const auto& bk = route.buckets[bi];
            if (bk.count <= kCbRows && use_cb_sw && use_cb_dn) {
                eb += sw_tiles_est * (cfg.glu_act == GluAct::Silu ? 3200u : 5200u);
                eg += sw_tiles_est * (sw_bias_flags ? 1408u : 1024u) + 256u;
            } else {
                const auto& t = templates[tpl++];
                eb += t->cores[c].bdc_bytes.size() * sw_n_grps;
                eg += t->cores[c].gdma_bytes.size() * sw_n_grps;
            }
            if (bk.count <= kCbRows && use_cb_sw && use_cb_dn) {
                eb += dn_tiles_est * (dn_bias_flags ? 2560u : 2048u);
                eg += dn_tiles_est * (dn_bias_flags ? 1024u : 768u) + 256u;
            } else {
                const auto& t = templates[tpl++];
                eb += t->cores[c].bdc_bytes.size() * dn_n_grps;
                eg += t->cores[c].gdma_bytes.size() * dn_n_grps;
            }
        }
        if (cfg.has_shared_expert && cfg.emit_shared_expert) {
            const auto& stpl = templates[tpl++];
            const auto& dtpl = templates[tpl++];
            eb += stpl->cores[c].bdc_bytes.size() + dtpl->cores[c].bdc_bytes.size() + 16384u;
            eg += stpl->cores[c].gdma_bytes.size() + dtpl->cores[c].gdma_bytes.size() + 16384u;
        }
        if (cfg.overlap_c2c_ar_elems > 0u && c + 1u == num_cores) {
            constexpr uint32_t kMaxC2cChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u);
            const size_t n_c2c = div_up(cfg.overlap_c2c_ar_elems, kMaxC2cChunkElems);
            eg += (n_c2c + 2u) * 512u;
        }
        out_bdc_cap[c] = align_up_sz(eb + 16384u, 4096u);
        out_gdma_cap[c] = align_up_sz(eg + 16384u, 4096u);
    }
}

// ============================================================================
// N-Core Bucketed Sparse MoE FFN Prefill & Continuous Batching (M >= 1):
//   Stage 1: N-core on-NPU 16-lane Gather (norm_x[M, H] -> packed_in[M*K, H])
//   Stage 2: Barrier-free FusedSwiGLU (cross-bucket zero-bubble for count<=kCbRows + templates)
//   Stage 3: Barrier-free DownProj (cross-bucket zero-bubble for count<=kCbRows + templates)
//   Stage 4: N-core 16-lane/core Vectorized Double-Buffered FP32 Weighted Scatter-Reduce
//   Supports wave-splitting, zero-copy external mapped ION buffers, and parallel flush!
// ============================================================================

uint32_t emit_moe_ffn_prefill_4core(
    MultiCoreCmdBuffer& cmd_buf,
    const MoeFfnPrefillConfig& cfg,
    const MoeRouteResult& route,
    bool finalize_in_workers,
    const std::function<void(uint32_t, size_t, size_t)>& on_core_finalized) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t dim_align = num_cores * 16u;
    if (cfg.M == 0 || cfg.M != route.M || route.top_k == 0 ||
        (cfg.hidden_size % dim_align) != 0 || (cfg.ffn_exp_size % dim_align) != 0) {
        throw std::invalid_argument("MoeFfnPrefillConfig: invalid dimensions or route mismatch");
    }
    if (cfg.has_shared_expert && (cfg.ffn_shexp_size == 0 || (cfg.ffn_shexp_size % dim_align) != 0)) {
        throw std::invalid_argument("MoeFfnPrefillConfig: ffn_shexp_size must be multiple of (num_cores*16)");
    }

    uint16_t msg = cfg.base_msg_id;
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    const uint16_t msg_start = cfg.emit_start_barrier ? next_msg() : 0u;
    if (cfg.direct_gather && (cfg.offset_gather_tok == UINT64_MAX || cfg.hidden_size > UINT16_MAX ||
                              cfg.hidden_size % (kEuBytes / 2) || cfg.offset_gather_tok % 4)) {
        throw std::invalid_argument("MoeFfnPrefillConfig: invalid indexed input layout");
    }
    const bool stage_input = cfg.emit_stage1_gather && !cfg.direct_gather;
    const uint16_t msg_after_gather = stage_input ? next_msg() : 0u;
    const uint16_t msg_after_swiglu = next_msg();
    const uint16_t msg_after_down = cfg.emit_stage4_scatter ? next_msg() : 0u;
    const uint16_t msg_end = cfg.emit_end_barrier ? next_msg() : 0u;
    const uint8_t total_engines = cmd_buf.total_engines();

    uint32_t peak_lmem = 0;
    const uint32_t H = cfg.hidden_size;
    const uint32_t P = cfg.M * route.top_k;
    const size_t b_beg = std::min<size_t>(cfg.bucket_begin, route.buckets.size());
    const size_t b_end = std::min<size_t>(cfg.bucket_end, route.buckets.size());

    // Split active wave buckets into small (count<=kCbRows, cross-bucket zero-bubble) vs large (cached templates)
    const bool sw_sliced = cfg.gate_sliced.enabled() && cfg.up_sliced.enabled();
    const bool dn_sliced = cfg.down_sliced.enabled();
    const uint32_t sw_slice_lim = sw_sliced ? gcd_u32(cfg.gate_sliced.slice_n, cfg.up_sliced.slice_n) : 0u;
    const uint32_t dn_slice_lim = dn_sliced ? cfg.down_sliced.slice_n : 0u;
    const uint32_t sw_grp_n = sw_sliced ? (num_cores * sw_slice_lim) : cfg.ffn_exp_size;
    const uint32_t sw_n_grps = cfg.ffn_exp_size / sw_grp_n;
    const uint32_t dn_grp_n = dn_sliced ? (num_cores * dn_slice_lim) : H;
    const uint32_t dn_n_grps = H / dn_grp_n;

    uint32_t cb_sw_tn = 0, cb_sw_pk = 0, cb_dn_tn = 0, cb_dn_pk = 0;
    const bool can_cb_sw = cfg.cross_bucket_zero_bubble &&
                           try_plan_cb_swiglu_lmem(H, cfg.ffn_exp_size, cfg.group_size,
                                                   cfg.gate_bits, cfg.up_bits, num_cores, sw_slice_lim,
                                                   cb_sw_tn, cb_sw_pk, cfg.gate_sym_zp, cfg.up_sym_zp,
                                                   cfg.glu_act, cfg.has_gate_exps_bias, cfg.has_up_exps_bias);
    const bool can_cb_dn = cfg.cross_bucket_zero_bubble &&
                           try_plan_cb_down_lmem(cfg.ffn_exp_size, H, cfg.group_size,
                                                 cfg.down_bits, num_cores, dn_slice_lim,
                                                 cb_dn_tn, cb_dn_pk, cfg.down_sym_zp,
                                                 cfg.has_down_exps_bias);

    std::vector<MoeExpertBucket> small_bks;
    std::vector<MoeExpertBucket> large_sw_bks;
    std::vector<MoeExpertBucket> large_dn_bks;
    small_bks.reserve(b_end - b_beg);
    for (size_t bi = b_beg; bi < b_end; ++bi) {
        const auto& bk = route.buckets[bi];
        if (bk.count <= kCbRows && can_cb_sw && can_cb_dn) {
            small_bks.push_back(bk);
        } else {
            large_sw_bks.push_back(bk);
            large_dn_bks.push_back(bk);
        }
    }
    const uint32_t g_lm_s = (sw_sliced && cfg.gate_sliced.lane_major) ? cfg.gate_sliced.slice_n : 0u;
    const uint32_t u_lm_s = (sw_sliced && cfg.up_sliced.lane_major) ? cfg.up_sliced.slice_n : 0u;
    const uint32_t d_lm_s = (dn_sliced && cfg.down_sliced.lane_major) ? cfg.down_sliced.slice_n : 0u;
    const uint8_t glu_act_u8 = static_cast<uint8_t>(cfg.glu_act);
    const uint8_t sw_bias_flags = (cfg.has_gate_exps_bias ? uint8_t{1} : uint8_t{0}) |
                                  (cfg.has_up_exps_bias ? uint8_t{2} : uint8_t{0});
    const uint8_t dn_bias_flags = cfg.has_down_exps_bias ? uint8_t{4} : uint8_t{0};
    const uint32_t glu_a_bits = (cfg.glu_act == GluAct::SwigluOai) ? f32_bits(cfg.glu_alpha) : 0u;
    const uint32_t glu_l_bits = (cfg.glu_act == GluAct::SwigluOai) ? f32_bits(cfg.glu_limit) : 0u;
    std::shared_ptr<const CbSwigluMicroSet> cb_sw_ms = nullptr;
    std::shared_ptr<const CbDownMicroSet> cb_dn_ms = nullptr;
    if (!small_bks.empty()) {
        peak_lmem = std::max(peak_lmem, std::max(cb_sw_pk, cb_dn_pk));
        const CbSwigluMicroKey swk{H, cfg.ffn_exp_size, cfg.group_size, cfg.gate_bits, cfg.up_bits, cb_sw_tn,
                                   cfg.gate_sym_zp, cfg.up_sym_zp, g_lm_s, u_lm_s, glu_act_u8,
                                   cfg.has_gate_exps_bias ? uint8_t{1} : uint8_t{0},
                                   cfg.has_up_exps_bias ? uint8_t{1} : uint8_t{0},
                                   glu_a_bits, glu_l_bits};
        const CbDownMicroKey dnk{cfg.ffn_exp_size, H, cfg.group_size, cfg.down_bits, cb_dn_tn, cfg.down_sym_zp, d_lm_s,
                                 cfg.has_down_exps_bias ? uint8_t{1} : uint8_t{0}};
        cb_sw_ms = get_or_build_cb_swiglu_micro(swk);
        cb_dn_ms = get_or_build_cb_down_micro(dnk);
    }

    std::vector<BucketTplKey> need_keys;
    need_keys.reserve(large_sw_bks.size() + large_dn_bks.size() + 2u);
    for (const auto& bk : large_sw_bks) {
        need_keys.push_back(BucketTplKey{0, sw_sliced ? uint8_t{1} : uint8_t{0}, num_cores,
                                         bk.count, H, sw_grp_n, cfg.ffn_exp_size, cfg.group_size,
                                         cfg.gate_bits, cfg.up_bits, cfg.gate_sym_zp, cfg.up_sym_zp,
                                         cfg.direct_gather ? cfg.M : 0u, g_lm_s, u_lm_s, glu_act_u8,
                                         sw_bias_flags, glu_a_bits, glu_l_bits});
    }
    for (const auto& bk : large_dn_bks) {
        need_keys.push_back(BucketTplKey{1, dn_sliced ? uint8_t{1} : uint8_t{0}, num_cores,
                                         bk.count, cfg.ffn_exp_size, dn_grp_n, H, cfg.group_size,
                                         cfg.down_bits, 0, cfg.down_sym_zp, 0, 0u, d_lm_s, 0u, 0,
                                         dn_bias_flags, 0u, 0u});
    }
    if (cfg.has_shared_expert && cfg.emit_shared_expert) {
        need_keys.push_back(BucketTplKey{0, 0, num_cores, cfg.M, H, cfg.ffn_shexp_size, cfg.ffn_shexp_size,
                                         cfg.group_size, cfg.shexp_gate_bits, cfg.shexp_up_bits,
                                         cfg.shexp_gate_sym_zp, cfg.shexp_up_sym_zp, 0u, 0u, 0u, glu_act_u8,
                                         0u, glu_a_bits, glu_l_bits});
        need_keys.push_back(BucketTplKey{1, 0, num_cores, cfg.M, cfg.ffn_shexp_size, H, H,
                                         cfg.group_size, cfg.shexp_down_bits, 0, cfg.shexp_down_sym_zp, 0, 0u, 0u, 0u, 0,
                                         0u, 0u, 0u});
    }
    const auto templates = resolve_bucket_templates(need_keys);
    const auto swiglu_tpls = templates.begin();
    const auto down_tpls = swiglu_tpls + large_sw_bks.size();
    for (const auto& tpl : templates) peak_lmem = std::max(peak_lmem, tpl->peak_lmem);

    const bool do_inline_shared = cfg.has_shared_expert && cfg.emit_shared_expert;
    BucketCache::Handle sh_swiglu_tpl = nullptr;
    BucketCache::Handle sh_down_tpl = nullptr;
    MultiCoreCmdBuffer sh_gate_cmd(cmd_buf.topology());
    std::array<CoreCmdTemplate, kCoreNum> sh_gate_tpls;
    if (do_inline_shared) {
        sh_swiglu_tpl = templates[templates.size() - 2];
        sh_down_tpl = templates.back();
        if (cfg.has_shared_gate) {
            for (uint32_t c = 0; c < num_cores; ++c) {
                sh_gate_cmd.core(c).set_record_cmd_offsets(true);
            }
            MoeSharedGateConfig sg;
            sg.M = cfg.M;
            sg.hidden_size = H;
            sg.tag_input = cfg.tag_act;
            sg.offset_input = cfg.offset_norm_x;
            sg.tag_weight = cfg.tag_weights;
            sg.offset_weight = cfg.offset_shexp_gate_inp;
            sg.weight_bf16 = cfg.shared_gate_bf16;
            sg.tag_output = cfg.tag_act;
            sg.offset_output = cfg.offset_shexp_gate_f;
            sg.emit_end_barrier = false;
            peak_lmem = std::max(peak_lmem, emit_moe_shared_gate_4core(sh_gate_cmd, sg));
            for (uint32_t c = 0; c < num_cores; ++c) {
                extract_core_template(sh_gate_cmd.core(c), /*num_kinds=*/0, sh_gate_tpls[c]);
            }
        }
    }

    // Stage 1 Gather: 16-lane reshaped [batch_rows, 16, 1, H/16] (8x deeper batching than lane-0!)
    const uint32_t w_lane = H / kNpuNum;
    const uint32_t w_lane_bf_eu = bf16_eu_stride(w_lane);
    const uint32_t row_lane_bytes = align64(w_lane_bf_eu * 2u);
    const uint32_t s1_batch_rows =
        std::max<uint32_t>(1u, std::min<uint32_t>(128u, (kLaneSize / 2u) / row_lane_bytes));
    if (stage_input) {
        peak_lmem = std::max(peak_lmem, s1_batch_rows * row_lane_bytes);
    }

    uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
    partition_cores(P, num_cores, p_start, p_len, /*prefer_multiple_16=*/false);

    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_cores(cfg.M, num_cores, m_start, m_len, /*prefer_multiple_16=*/false);

    // Pre-encode Stage 1 16-lane micro-descriptors ONCE
    const auto s1_s2l_16 = make_s2l_3d_16lane(1u, w_lane, DmaFormat::Bf16, cfg.tag_act, 0u, 0u).encode();
    auto make_s1_l2s_16_raw = [&](uint32_t cur_b) {
        DmaTensorDesc d;
        d.stride_enable = 1;
        d.src_data_format = DmaFormat::Bf16;
        d.src_nsize = static_cast<uint16_t>(cur_b);
        d.src_csize = static_cast<uint16_t>(kNpuNum);
        d.src_hsize = 1;
        d.src_wsize = static_cast<uint16_t>(w_lane);
        d.src_nstride = row_lane_bytes / 2u;
        d.src_cstride = w_lane_bf_eu;
        d.src_hstride = w_lane_bf_eu;
        d.src_wstride = 1;
        d.dst_nsize = static_cast<uint16_t>(cur_b);
        d.dst_csize = static_cast<uint16_t>(kNpuNum);
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(w_lane);
        d.dst_nstride = H;
        d.dst_cstride = w_lane;
        d.dst_hstride = w_lane;
        d.dst_wstride = 1;
        d.src_addr = make_lmem_dma_addr(0u);
        d.dst_addr = make_tagged_addr(cfg.tag_act, 0u);
        return d.encode();
    };
    const auto s1_l2s_full = make_s1_l2s_16_raw(s1_batch_rows);

    // Stage 4 Scatter-Reduce pre-encoded descriptors:
    //   - vectorize_scatter_64lane == true: 16-lane/core (64-lane total!) double-buffered tmp_bf[2]
    //     + overlapped out_bf[2] L2S!
    //   - vectorize_scatter_64lane == false: legacy lane-0 path (for ablation)
    const bool use_vec_s4 = cfg.vectorize_scatter_64lane &&
                            (lmem_bytes(kNpuNum, w_lane, TiuPrec::Fp32) * 2u +
                             lmem_bytes(kNpuNum, w_lane, TiuPrec::Bf16) * 4u + 1024u <= kLaneSize);
    auto cap_ar = [](auto&& emit_fn) {
        CoreCmdStream cs(0);
        emit_fn(cs);
        std::array<uint8_t, ArDesc::kSize> out{};
        std::memcpy(out.data(), cs.bdc_bytes().data(), ArDesc::kSize);
        return out;
    };
    auto cap_bc = [](auto&& emit_fn) {
        CoreCmdStream cs(0);
        emit_fn(cs);
        std::array<uint8_t, CwBcDesc::kSize> out{};
        std::memcpy(out.data(), cs.bdc_bytes().data(), CwBcDesc::kSize);
        return out;
    };

    // Vectorized 64-lane Stage 4 (Batched N<=64 when offset_routing_w_t provided -> 64x fewer BDC cmds!)
    const uint32_t w_lane_f32_bytes = align64(f32_eu_stride(w_lane) * 4u);
    const uint32_t w_lane_bf_bytes = w_lane_bf_eu * 2u;
    uint32_t s4_nb = 0;
    if (cfg.emit_stage4_scatter && use_vec_s4 && cfg.offset_routing_w_t != UINT64_MAX && cfg.M >= 8u) {
        const uint32_t max_core_m = *std::max_element(m_len, m_len + num_cores);
        for (uint32_t cand : {64u, 32u, 16u, 8u}) {
            uint32_t nb = std::min(cand, max_core_m);
            if (nb < 4u) continue;
            uint32_t est = 2u * nb * w_lane_f32_bytes +
                           4u * align64(nb * w_lane_bf_bytes) +
                           4u * align64(f32_eu_stride(nb) * 4u) + 512u;
            if (est <= kLaneSize) {
                s4_nb = nb;
                break;
            }
        }
    }
    const bool use_batched_s4 = (s4_nb >= 4u);

    // Pre-encoded descriptors for Batched N-token 64-lane Stage 4
    struct BatchedS4Raw {
        uint32_t nb = 0;
        uint32_t v_tmpbf[2] = {0, 0};
        std::array<uint8_t, DmaTensorDesc::kSize> s2l_row[2]{};
        std::array<uint8_t, DmaTensorDesc::kSize> s2l_blk[2]{};
        std::array<uint8_t, DmaTensorDesc::kSize> l2s_out[2]{};
        std::array<uint8_t, DmaTensorDesc::kSize> s2l_w[2]{};
        std::array<uint8_t, CwBcDesc::kSize> lbc_w[2]{};
        std::array<uint8_t, ArDesc::kSize> cast_bf_to_acc[2]{};
        std::array<uint8_t, ArDesc::kSize> zero_acc{};
        std::array<uint8_t, ArDesc::kSize> cast_bf_to_tmp[2]{};
        std::array<uint8_t, ArDesc::kSize> mul_tmp_w[2]{};
        std::array<uint8_t, ArDesc::kSize> add_acc_tmp{};
        std::array<uint8_t, ArDesc::kSize> cast_acc_to_out[2]{};
    };
    auto build_batched_s4_raw = [&](uint32_t nb, uint32_t& out_peak) -> BatchedS4Raw {
        BatchedS4Raw r;
        r.nb = nb;
        uint32_t sc = 0;
        // Keep the same LMEM addresses for a full tile and its tail. The
        // first weight DMA for tile i overlaps the output store for i-1.
        // Shrinking allocations to nb can overwrite that live output (e.g.
        // 64 + 48 rows per core, H=2048). Only transfer extents may shrink.
        const uint32_t v_acc = sc;  sc += align64(s4_nb * w_lane_f32_bytes);
        const uint32_t v_tmpf = sc; sc += align64(s4_nb * w_lane_f32_bytes);
        const uint32_t bf_sz = align64(s4_nb * w_lane_bf_bytes);
        r.v_tmpbf[0] = sc; sc += bf_sz;
        r.v_tmpbf[1] = sc; sc += bf_sz;
        const uint32_t v_outbf[2] = {sc, sc + bf_sz}; sc += 2u * bf_sz;
        const uint32_t w_sz = align64(f32_eu_stride(s4_nb) * 4u);
        const uint32_t v_w0[2] = {sc, sc + w_sz}; sc += 2u * w_sz;
        const uint32_t v_wbc[2] = {sc, sc + w_sz}; sc += 2u * w_sz;
        out_peak = std::max(out_peak, sc);

        auto emit_ar_n = [&](ArEuType op, TiuPrec dp, TiuPrec sp, uint8_t opd_num,
                             uint32_t dst, uint32_t s0, uint32_t s1, bool bcast_n_w) {
            return cap_ar([&](CoreCmdStream& cs) {
                ArDesc a;
                a.tsk_eu_typ = op;
                a.tsk_opd_num = opd_num;
                a.opt_res0_prec = dp;
                a.opt_opd0_prec = sp;
                a.opt_opd1_prec = sp;
                a.res0_n = static_cast<uint16_t>(nb);
                a.res0_c = static_cast<uint16_t>(kNpuNum);
                a.res0_w = static_cast<uint16_t>(w_lane);
                a.res0_addr = dst;
                a.opd0_addr = s0;
                a.opd1_addr = s1;
                if (bcast_n_w) {
                    a.short_opd1_str = ShortStride::UserStride;
                    a.opd1_n_str = 1;
                    a.opd1_c_str = 0;
                    a.opd1_h_str = 0;
                    a.opd1_w_str = 0;
                }
                cs.emit_ar(a);
            });
        };

        for (int b = 0; b < 2; ++b) {
            r.s2l_row[b] = make_s2l_3d_16lane(1u, w_lane, DmaFormat::Bf16, cfg.tag_act, 0u, r.v_tmpbf[b]).encode();
            r.s2l_blk[b] = make_s2l_3d_16lane(nb, w_lane, DmaFormat::Bf16, cfg.tag_act, 0u, r.v_tmpbf[b]).encode();
            r.l2s_out[b] = make_l2s_3d_16lane(nb, w_lane, DmaFormat::Bf16, v_outbf[b], cfg.tag_act, 0u).encode();
            r.s2l_w[b] = make_s2l_2d(1u, nb, cfg.M, DmaFormat::Fp32, cfg.tag_act, 0u, v_w0[b]).encode();
            r.lbc_w[b] = cap_bc([&](CoreCmdStream& cs) {
                emit_lane_bcast_f32(cs, nb, v_wbc[b], v_w0[b]);
            });
            r.cast_bf_to_acc[b] = emit_ar_n(ArEuType::Cast, TiuPrec::Fp32, TiuPrec::Bf16, 1, v_acc, r.v_tmpbf[b], 0, false);
            r.cast_bf_to_tmp[b] = emit_ar_n(ArEuType::Cast, TiuPrec::Fp32, TiuPrec::Bf16, 1, v_tmpf, r.v_tmpbf[b], 0, false);
            r.mul_tmp_w[b] = emit_ar_n(ArEuType::Mul, TiuPrec::Fp32, TiuPrec::Fp32, 2, v_tmpf, v_tmpf, v_wbc[b], true);
            r.cast_acc_to_out[b] = emit_ar_n(ArEuType::Cast, TiuPrec::Bf16, TiuPrec::Fp32, 1, v_outbf[b], v_acc, 0, false);
        }
        r.zero_acc = cap_ar([&](CoreCmdStream& cs) {
            ArDesc a;
            a.tsk_eu_typ = ArEuType::And;
            a.tsk_opd_num = 2;
            a.opt_opd1_const = 1;
            a.opt_res0_prec = TiuPrec::Int32;
            a.opt_opd0_prec = TiuPrec::Int32;
            a.opt_opd1_prec = TiuPrec::Int32;
            a.opt_res0_sign = 0; a.opt_opd0_sign = 0; a.opt_opd1_sign = 0;
            a.res0_n = static_cast<uint16_t>(nb);
            a.res0_c = static_cast<uint16_t>(kNpuNum);
            a.res0_w = static_cast<uint16_t>(w_lane);
            a.res0_addr = v_acc;
            a.opd0_addr = v_acc;
            a.opd1_addr = 0u;
            cs.emit_ar(a);
        });
        r.add_acc_tmp = emit_ar_n(ArEuType::Add, TiuPrec::Fp32, TiuPrec::Fp32, 2, v_acc, v_acc, v_tmpf, false);
        return r;
    };

    BatchedS4Raw bs4_full;
    std::array<BatchedS4Raw, kCoreNum> bs4_tail;
    if (use_batched_s4) {
        bs4_full = build_batched_s4_raw(s4_nb, peak_lmem);
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t rem = m_len[c] % s4_nb;
            if (rem > 0) bs4_tail[c] = build_batched_s4_raw(rem, peak_lmem);
        }
    }

    // Per-token Vectorized 64-lane Stage 4 raw descriptors (fallback when offset_routing_w_t not provided)
    struct VecS4Raw {
        std::array<uint8_t, DmaTensorDesc::kSize> s2l_tmp[2]{};
        std::array<uint8_t, DmaTensorDesc::kSize> l2s_out[2]{};
        std::array<uint8_t, DmaTensorDesc::kSize> s2l_sg{};
        std::array<uint8_t, CwBcDesc::kSize> lbc_sg{};
        std::array<uint8_t, ArDesc::kSize> cast_bf_to_acc[2]{};
        std::array<uint8_t, ArDesc::kSize> zero_acc{};
        std::array<uint8_t, ArDesc::kSize> cast_bf_to_tmp[2]{};
        std::array<uint8_t, ArDesc::kSize> mul_tmp_const{};
        std::array<uint8_t, ArDesc::kSize> mul_tmp_sg{};
        std::array<uint8_t, ArDesc::kSize> add_acc_tmp{};
        std::array<uint8_t, ArDesc::kSize> cast_acc_to_out[2]{};
        uint32_t width = 0, peak = 0;
        uint8_t tag = 0;
    };
    // Vector scatter descriptors have no token or expert addresses until
    // patching. Reuse one per submitting thread across same-width layers.
    static thread_local VecS4Raw last_vec;
    if (cfg.emit_stage4_scatter && use_vec_s4 && !use_batched_s4) {
        if (last_vec.width != w_lane || last_vec.tag != cfg.tag_act) {
            VecS4Raw vs4;
            uint32_t sc = 0;
            const uint32_t v_acc = sc;    sc += lmem_bytes(kNpuNum, w_lane, TiuPrec::Fp32);
            const uint32_t v_tmpf = sc;   sc += lmem_bytes(kNpuNum, w_lane, TiuPrec::Fp32);
            const uint32_t v_bf_sz = lmem_bytes(kNpuNum, w_lane, TiuPrec::Bf16);
            const uint32_t v_tmpbf[2] = {sc, sc + v_bf_sz}; sc += 2u * v_bf_sz;
            const uint32_t v_outbf[2] = {sc, sc + v_bf_sz}; sc += 2u * v_bf_sz;
            const uint32_t v_sg0 = sc;    sc += lmem_bytes(1u, 1u, TiuPrec::Fp32);
            const uint32_t v_sgbc = sc;   sc += lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32);
            vs4.peak = sc;

            vs4.s2l_sg = make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, 0u, v_sg0).encode();
            vs4.lbc_sg = cap_bc([&](CoreCmdStream& cs) {
                emit_lane_bcast_f32(cs, 1u, v_sgbc, v_sg0);
            });
            for (int b = 0; b < 2; ++b) {
                vs4.s2l_tmp[b] = make_s2l_3d_16lane(1u, w_lane, DmaFormat::Bf16, cfg.tag_act, 0u, v_tmpbf[b]).encode();
                vs4.l2s_out[b] = make_l2s_3d_16lane(1u, w_lane, DmaFormat::Bf16, v_outbf[b], cfg.tag_act, 0u).encode();
                vs4.cast_bf_to_acc[b] = cap_ar([&](CoreCmdStream& cs) {
                    emit_ar_cast(cs, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, v_acc, v_tmpbf[b]);
                });
                vs4.cast_bf_to_tmp[b] = cap_ar([&](CoreCmdStream& cs) {
                    emit_ar_cast(cs, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, v_tmpf, v_tmpbf[b]);
                });
                vs4.cast_acc_to_out[b] = cap_ar([&](CoreCmdStream& cs) {
                    emit_ar_cast(cs, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, v_outbf[b], v_acc);
                });
            }
            vs4.zero_acc = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_zero_f32(cs, kNpuNum, w_lane, v_acc);
            });
            vs4.mul_tmp_const = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_const(cs, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, v_tmpf, v_tmpf, 0u);
            });
            vs4.mul_tmp_sg = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_bcast_cw(cs, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, v_tmpf, v_tmpf, v_sgbc);
            });
            vs4.add_acc_tmp = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_bin(cs, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, v_acc, v_acc, v_tmpf);
            });
            vs4.width = w_lane;
            vs4.tag = cfg.tag_act;
            last_vec = vs4;
        }
        peak_lmem = std::max(peak_lmem, last_vec.peak);
    }
    const auto& vs4 = last_vec;


    // Legacy lane-0 Stage 4 raw descriptors (only built when !use_vec_s4)
    const uint32_t w_tile = std::min<uint32_t>(H, 2048u);
    uint32_t sr_cur = 0;
    const uint32_t acc_f = sr_cur;  sr_cur += lmem_bytes(1u, w_tile, TiuPrec::Fp32);
    const uint32_t tmp_bf = sr_cur; sr_cur += lmem_bytes(1u, w_tile, TiuPrec::Bf16);
    const uint32_t tmp_f = sr_cur;  sr_cur += lmem_bytes(1u, w_tile, TiuPrec::Fp32);
    const uint32_t sg_s = sr_cur;   sr_cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
    const auto s4_sg_s2l = make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, 0u, sg_s).encode();
    struct Stage4TileRaw {
        uint32_t w_off = 0;
        std::array<uint8_t, DmaTensorDesc::kSize> s2l_bf{};
        std::array<uint8_t, DmaTensorDesc::kSize> l2s_bf{};
        std::array<uint8_t, ArDesc::kSize> cast_bf_to_acc{};
        std::array<uint8_t, ArDesc::kSize> zero_acc{};
        std::array<uint8_t, ArDesc::kSize> cast_bf_to_tmp{};
        std::array<uint8_t, ArDesc::kSize> mul_tmp_const{};
        std::array<uint8_t, ArDesc::kSize> mul_tmp_sg{};
        std::array<uint8_t, ArDesc::kSize> add_acc_tmp{};
        std::array<uint8_t, ArDesc::kSize> cast_acc_to_bf{};
    };
    std::vector<Stage4TileRaw> s4_tiles;
    if (cfg.emit_stage4_scatter && !use_vec_s4) {
        peak_lmem = std::max(peak_lmem, sr_cur);
        for (uint32_t w_off = 0; w_off < H; w_off += w_tile) {
            const uint32_t wt = std::min(w_tile, H - w_off);
            Stage4TileRaw tr;
            tr.w_off = w_off;
            tr.s2l_bf = make_s2l_2d(1u, wt, H, DmaFormat::Bf16, cfg.tag_act, 0u, tmp_bf).encode();
            tr.l2s_bf = make_l2s_2d(1u, wt, H, DmaFormat::Bf16, tmp_bf, cfg.tag_act, 0u).encode();
            tr.cast_bf_to_acc = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_cast(cs, TiuPrec::Fp32, TiuPrec::Bf16, 1u, wt, acc_f, tmp_bf);
            });
            tr.zero_acc = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_zero_f32(cs, 1u, wt, acc_f);
            });
            tr.cast_bf_to_tmp = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_cast(cs, TiuPrec::Fp32, TiuPrec::Bf16, 1u, wt, tmp_f, tmp_bf);
            });
            tr.mul_tmp_const = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_const(cs, ArEuType::Mul, TiuPrec::Fp32, 1u, wt, tmp_f, tmp_f, 0u);
            });
            tr.mul_tmp_sg = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_bcast_w(cs, ArEuType::Mul, TiuPrec::Fp32, 1u, wt, tmp_f, tmp_f, sg_s);
            });
            tr.add_acc_tmp = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_bin(cs, ArEuType::Add, TiuPrec::Fp32, 1u, wt, acc_f, acc_f, tmp_f);
            });
            tr.cast_acc_to_bf = cap_ar([&](CoreCmdStream& cs) {
                emit_ar_cast(cs, TiuPrec::Bf16, TiuPrec::Fp32, 1u, wt, tmp_bf, acc_f);
            });
            s4_tiles.push_back(tr);
        }
    }

    auto assemble_core = [&](uint32_t c) {
        CoreCmdStream& st = cmd_buf.core(c);

        if (!st.has_external_buffers()) {
            size_t est_bdc = 4096u + static_cast<size_t>(m_len[c]) * (route.top_k * 4u + 8u) * 64u;
            size_t est_gdma = 4096u + static_cast<size_t>(p_len[c]) * 112u +
                              static_cast<size_t>(m_len[c]) * (route.top_k + 6u) * 96u;
            for (size_t bi = 0; bi < large_sw_bks.size(); ++bi) {
                est_bdc += swiglu_tpls[bi]->cores[c].bdc_bytes.size();
                est_gdma += swiglu_tpls[bi]->cores[c].gdma_bytes.size();
            }
            for (size_t bi = 0; bi < large_dn_bks.size(); ++bi) {
                est_bdc += down_tpls[bi]->cores[c].bdc_bytes.size();
                est_gdma += down_tpls[bi]->cores[c].gdma_bytes.size();
            }
            if (sh_swiglu_tpl) {
                est_bdc += sh_swiglu_tpl->cores[c].bdc_bytes.size() + sh_down_tpl->cores[c].bdc_bytes.size() +
                           sh_gate_tpls[c].bdc_bytes.size();
                est_gdma += sh_swiglu_tpl->cores[c].gdma_bytes.size() + sh_down_tpl->cores[c].gdma_bytes.size() +
                            sh_gate_tpls[c].gdma_bytes.size();
            }
            st.reserve_bytes(st.bdc_size() + est_bdc, st.gdma_size() + est_gdma);
        }

        auto emit_core_barrier = [&](uint16_t raw_msg) {
            if (num_cores > 1u) {
                st.emit_msg_sync(cmd_buf.map_msg_id(raw_msg), total_engines);
            }
        };

        if (cfg.emit_start_barrier) {
            emit_core_barrier(msg_start);
        }

        std::array<uint8_t, DmaTensorDesc::kSize> dma_tmp{};

        // Stage 1: 16-lane reshaped Gather (8x deeper batching, zero BitWriter!)
        if (stage_input) {
            const uint32_t pb = p_start[c];
            const uint32_t pl = p_len[c];
            // The routing permutation is shared by all H columns. A single
            // DDR-to-DDR gather per core avoids O(M * top_k) scalar DMAs.
            const bool indexed = cfg.offset_gather_tok != UINT64_MAX && H <= UINT16_MAX;
            if (indexed && pl) {
                DmaGatherDesc d;
                d.src_data_format = DmaFormat::Bf16;
                d.src_hstride = d.dst_hstride = d.src_wsize = d.dst_wsize = static_cast<uint16_t>(H);
                d.src_hsize = cfg.M;
                d.dst_hsize = d.index_hsize = pl;
                d.src_cstride = H * cfg.M;
                d.dst_cstride = H * pl;
                d.index_cstride = pl;
                d.src_addr = make_tagged_addr(cfg.tag_act, cfg.offset_norm_x);
                d.dst_addr = make_tagged_addr(cfg.tag_act, cfg.offset_packed_in + uint64_t(pb) * H * 2);
                d.index_addr = make_tagged_addr(cfg.tag_act, cfg.offset_gather_tok + uint64_t(pb) * 4);
                st.emit_dma_gather(d);
            }
            for (uint32_t off = 0; !indexed && off < pl; off += s1_batch_rows) {
                const uint32_t cur_b = std::min(s1_batch_rows, pl - off);
                dma_tmp = s1_s2l_16;
                for (uint32_t r = 0; r < cur_b; ++r) {
                    const uint32_t tok = route.gather_tok[pb + off + r];
                    patch_dma_addr64(dma_tmp.data(), false,
                                     make_tagged_addr(cfg.tag_act,
                                                      cfg.offset_norm_x + static_cast<uint64_t>(tok) * H * 2ULL));
                    patch_dma_addr64(dma_tmp.data(), true, make_lmem_dma_addr(r * row_lane_bytes));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                }
                auto l2s_raw = (cur_b == s1_batch_rows) ? s1_l2s_full : make_s1_l2s_16_raw(cur_b);
                patch_dma_addr64(l2s_raw.data(), true,
                                 make_tagged_addr(cfg.tag_act,
                                                  cfg.offset_packed_in + static_cast<uint64_t>(pb + off) * H * 2ULL));
                st.emit_raw_gdma_dep(l2s_raw.data(), DmaTensorDesc::kSize);
            }
            emit_core_barrier(msg_after_gather);
        }

        // Optional concurrent 2-chip C2C BF16 AllReduce on Core 3 GDMA + CDMA (zero cross-core barriers!):
        // Ping-pongs 512 KiB chunks through L2[0..1] while Cores 0..3 execute MoE Stage 2 & Stage 3.
        const bool do_overlap_c2c =
            (cfg.overlap_c2c_ar_elems > 0u) && (num_cores == kCoreNum) && (cmd_buf.core_start() == 0u) &&
            (c + 1u == num_cores);
        constexpr uint32_t kC2cChunkElems = static_cast<uint32_t>(kL2SramSizeBytes / 4u); // 262144 BF16 = 512 KiB
        constexpr uint64_t kC2cL2HalfBytes = kL2SramSizeBytes / 2u;
        const uint32_t c2c_n_chunks = do_overlap_c2c ? div_up(cfg.overlap_c2c_ar_elems, kC2cChunkElems) : 0u;
        uint32_t c2c_next_k = 0u;
        uint32_t c2c_seq = cfg.overlap_c2c_ar_seq_base;
        auto c2c_emit_stage = [&](uint32_t k) {
            const uint32_t elem_off = k * kC2cChunkElems;
            const uint32_t cnt = std::min(kC2cChunkElems, cfg.overlap_c2c_ar_elems - elem_off);
            const uint64_t l2_addr = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kC2cL2HalfBytes;
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = make_tagged_addr(cfg.overlap_c2c_ar_tag,
                                           cfg.overlap_c2c_ar_offset + static_cast<uint64_t>(elem_off) * 2ULL);
            dg.dst_addr = l2_addr;
            dg.cmd_id_dep = 0;
            st.emit_dma_general(dg, PatchRole::None, PatchRole::None, 0, /*keep_dep=*/true);
        };
        auto c2c_emit_drain = [&](uint32_t k) {
            const uint32_t elem_off = k * kC2cChunkElems;
            const uint32_t cnt = std::min(kC2cChunkElems, cfg.overlap_c2c_ar_elems - elem_off);
            const uint64_t l2_addr = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kC2cL2HalfBytes;
            DmaGeneralDesc dg;
            dg.src_data_format = DmaFormat::Bf16;
            dg.src_wsize = cnt;
            dg.src_addr = l2_addr;
            dg.dst_addr = make_tagged_addr(cfg.overlap_c2c_ar_tag,
                                           cfg.overlap_c2c_ar_offset + static_cast<uint64_t>(elem_off) * 2ULL);
            dg.cmd_id_dep = 0;
            st.emit_dma_general(dg, PatchRole::None, PatchRole::None, 0, /*keep_dep=*/true);
        };
        auto c2c_gdma_sync = [&](uint8_t mid) {
            st.emit_dma_sys(DmaSysDesc::send_msg(mid, 2u, 0u));
            st.emit_dma_sys(DmaSysDesc::wait_msg(mid, 2u, 0u));
        };
        auto c2c_kick_cdma = [&](uint32_t k) {
            auto& cdma = cmd_buf.cdma();
            const uint32_t elem_off = k * kC2cChunkElems;
            const uint32_t cnt = std::min(kC2cChunkElems, cfg.overlap_c2c_ar_elems - elem_off);
            const uint64_t l2_addr = kL2SramBaseAddr + static_cast<uint64_t>(k & 1u) * kC2cL2HalfBytes;
            const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);
            c2c_gdma_sync(ccl_pre);
            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_pre, 2u);
            cdma.emit_tx_wait_msg(ccl_pre, 2u);
            cdma.emit_nop();

            CdmaSendDesc sd;
            sd.intr_en = 1;
            sd.stride_enable = 1;
            sd.nchw_copy = 1;
            sd.src_data_format = DmaFormat::Bf16;
            sd.psum_op = 1;
            sd.n_elems = cnt;
            sd.src_addr = make_tagged_addr(cfg.overlap_c2c_ar_tag,
                                           cfg.overlap_c2c_ar_offset + static_cast<uint64_t>(elem_off) * 2ULL);
            cdma.emit_send(sd);

            CdmaRecvDesc rd;
            rd.intr_en = 0;
            rd.stride_enable = 1;
            rd.nchw_copy = 0;
            rd.dst_data_format = DmaFormat::Bf16;
            rd.reduce_op = CdmaReduceOp::Add;
            rd.n_elems = cnt;
            rd.dst_addr = l2_addr;
            cdma.emit_recv(rd);

            cdma.emit_nop();
            cdma.emit_tx_send_msg(ccl_post, 2u);
            cdma.emit_tx_wait_msg(ccl_post, 2u);
            cdma.emit_nop();
        };
        auto c2c_finish_and_advance = [&]() {
            if (c2c_next_k >= c2c_n_chunks) return;
            const uint32_t k = c2c_next_k;
            const uint8_t ccl_pre = static_cast<uint8_t>(kC2cCdmaSyncBase + ((c2c_seq & 1u) ? 2u : 0u));
            const uint8_t ccl_post = static_cast<uint8_t>(ccl_pre + 1u);
            if (k + 1u < c2c_n_chunks) {
                c2c_emit_stage(k + 1u);
            }
            c2c_gdma_sync(ccl_post);
            ++c2c_seq;
            ++c2c_next_k;
            if (c2c_next_k < c2c_n_chunks) {
                c2c_kick_cdma(c2c_next_k);
            }
            c2c_emit_drain(k);
        };
        const size_t c2c_total_slots = large_sw_bks.size() + large_dn_bks.size();
        size_t c2c_slot_idx = 0u;
        if (do_overlap_c2c && c2c_n_chunks > 0u) {
            c2c_emit_stage(0u);
            c2c_kick_cdma(0u);
        }

        // Stage 2: Barrier-free FusedSwiGLU (cross-bucket zero-bubble for small buckets + cached templates!)
        if (!small_bks.empty()) {
            emit_cb_small_buckets_swiglu_core(st, c, num_cores, cfg, small_bks, cb_sw_tn, *cb_sw_ms);
        }
        const uint8_t sh_sw_tags[6] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights,
                                       cfg.tag_weights, cfg.tag_weights, cfg.tag_weights};
        const uint64_t g_bias_str = cfg.gate_exps_bias_stride
                                        ? cfg.gate_exps_bias_stride
                                        : static_cast<uint64_t>(cfg.ffn_exp_size) * 4ULL;
        const uint64_t u_bias_str = cfg.up_exps_bias_stride
                                        ? cfg.up_exps_bias_stride
                                        : static_cast<uint64_t>(cfg.ffn_exp_size) * 4ULL;
        for (size_t bi = 0; bi < large_sw_bks.size(); ++bi) {
            const auto& bk = large_sw_bks[bi];
            const uint64_t e = bk.expert_id;
            const uint64_t in = cfg.direct_gather ? cfg.offset_norm_x
                                                  : cfg.offset_packed_in + uint64_t(bk.row_offset) * H * 2;
            const uint64_t ids = cfg.direct_gather ? cfg.offset_gather_tok + uint64_t(bk.row_offset) * 4 : 0;
            if (sw_sliced) {
                const auto& gsl = cfg.gate_sliced;
                const auto& usl = cfg.up_sliced;
                for (uint32_t grp = 0; grp < sw_n_grps; ++grp) {
                    const uint32_t n_abs = grp * sw_grp_n + c * sw_slice_lim;
                    const uint32_t gs_id = n_abs / gsl.slice_n;
                    const uint32_t gln = n_abs % gsl.slice_n;
                    const uint32_t us_id = n_abs / usl.slice_n;
                    const uint32_t uln = n_abs % usl.slice_n;
                    const uint64_t gln_row = gsl.lane_major ? static_cast<uint64_t>(gln / kNpuNum)
                                                            : static_cast<uint64_t>(gln);
                    const uint64_t gln_w1_row = (gsl.lane_major && (gsl.p1_kb % kEuBytes) == 0)
                                                    ? static_cast<uint64_t>(gln / kNpuNum)
                                                    : static_cast<uint64_t>(gln);
                    const uint64_t uln_row = usl.lane_major ? static_cast<uint64_t>(uln / kNpuNum)
                                                            : static_cast<uint64_t>(uln);
                    const uint64_t uln_w1_row = (usl.lane_major && (usl.p1_kb % kEuBytes) == 0)
                                                    ? static_cast<uint64_t>(uln / kNpuNum)
                                                    : static_cast<uint64_t>(uln);
                    uint8_t sw_tags_buf[12] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights, cfg.tag_weights,
                                               cfg.tag_weights, cfg.tag_weights, cfg.tag_weights, cfg.tag_weights};
                    uint64_t sw_bases_buf[12] = {
                        in,
                        cfg.offset_packed_swiglu +
                            (static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size + grp * sw_grp_n) * 2ULL,
                        gsl.w0_base + static_cast<uint64_t>(gs_id) * gsl.w0_slice_stride +
                            e * gsl.w0_exp_stride + gln_row * gsl.p0_kb,
                        gsl.w1_base + static_cast<uint64_t>(gs_id) * gsl.w1_slice_stride +
                            e * gsl.w1_exp_stride + gln_w1_row * gsl.p1_kb,
                        gsl.q_base + static_cast<uint64_t>(gs_id) * gsl.q_slice_stride +
                            e * gsl.q_exp_stride + gln_row * gsl.ng * gsl.q_elem_bytes,
                        usl.w0_base + static_cast<uint64_t>(us_id) * usl.w0_slice_stride +
                            e * usl.w0_exp_stride + uln_row * usl.p0_kb,
                        usl.w1_base + static_cast<uint64_t>(us_id) * usl.w1_slice_stride +
                            e * usl.w1_exp_stride + uln_w1_row * usl.p1_kb,
                        usl.q_base + static_cast<uint64_t>(us_id) * usl.q_slice_stride +
                            e * usl.q_exp_stride + uln_row * usl.ng * usl.q_elem_bytes,
                    };
                    size_t nk = 8;
                    if (cfg.direct_gather) {
                        sw_tags_buf[nk] = cfg.tag_act;
                        sw_bases_buf[nk++] = ids;
                    }
                    if (cfg.has_gate_exps_bias) {
                        sw_tags_buf[nk] = cfg.tag_exps_bias;
                        sw_bases_buf[nk++] = cfg.offset_gate_exps_bias + e * g_bias_str +
                                             static_cast<uint64_t>(grp) * sw_grp_n * 4ULL;
                    }
                    if (cfg.has_up_exps_bias) {
                        sw_tags_buf[nk] = cfg.tag_exps_bias;
                        sw_bases_buf[nk++] = cfg.offset_up_exps_bias + e * u_bias_str +
                                             static_cast<uint64_t>(grp) * sw_grp_n * 4ULL;
                    }
                    st.append_template(swiglu_tpls[bi]->cores[c], sw_tags_buf, sw_bases_buf);
                }
            } else {
                uint8_t sw_tags_buf[12] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights,
                                           cfg.tag_weights, cfg.tag_weights, cfg.tag_weights};
                uint64_t sw_bases_buf[12] = {
                    in,
                    cfg.offset_packed_swiglu + static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size * 2ULL,
                    cfg.base_gate_w + e * cfg.stride_gate,
                    cfg.base_gate_q + e * cfg.stride_gate,
                    cfg.base_up_w + e * cfg.stride_up,
                    cfg.base_up_q + e * cfg.stride_up,
                };
                size_t nk = 6;
                if (cfg.direct_gather) {
                    sw_tags_buf[nk] = cfg.tag_act;
                    sw_bases_buf[nk++] = ids;
                }
                if (cfg.has_gate_exps_bias) {
                    sw_tags_buf[nk] = cfg.tag_exps_bias;
                    sw_bases_buf[nk++] = cfg.offset_gate_exps_bias + e * g_bias_str;
                }
                if (cfg.has_up_exps_bias) {
                    sw_tags_buf[nk] = cfg.tag_exps_bias;
                    sw_bases_buf[nk++] = cfg.offset_up_exps_bias + e * u_bias_str;
                }
                st.append_template(swiglu_tpls[bi]->cores[c], sw_tags_buf, sw_bases_buf);
            }
            if (do_overlap_c2c && c2c_total_slots > 0u) {
                ++c2c_slot_idx;
                const uint32_t target_done = static_cast<uint32_t>(
                    (static_cast<uint64_t>(c2c_slot_idx) * c2c_n_chunks) / c2c_total_slots);
                while (c2c_next_k < target_done) c2c_finish_and_advance();
            }
        }
        if (sh_swiglu_tpl) {
            const uint64_t sh_bases[6] = {
                cfg.offset_norm_x,
                cfg.offset_shexp_swiglu,
                cfg.offset_shexp_gate_w,
                cfg.offset_shexp_gate_q,
                cfg.offset_shexp_up_w,
                cfg.offset_shexp_up_q,
            };
            st.append_template(sh_swiglu_tpl->cores[c], sh_sw_tags, sh_bases);
            if (cfg.has_shared_gate) {
                st.append_template(sh_gate_tpls[c], nullptr, nullptr);
            }
        }
        emit_core_barrier(msg_after_swiglu);

        // Stage 3: Barrier-free DownProj (cross-bucket zero-bubble for small buckets + cached templates!)
        if (!small_bks.empty()) {
            emit_cb_small_buckets_down_core(st, c, num_cores, cfg, small_bks, cb_dn_tn, *cb_dn_ms);
        }
        const uint8_t sh_dn_tags[4] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights, cfg.tag_weights};
        for (size_t bi = 0; bi < large_dn_bks.size(); ++bi) {
            const auto& bk = large_dn_bks[bi];
            const uint64_t e = bk.expert_id;
            if (dn_sliced) {
                const auto& dsl = cfg.down_sliced;
                for (uint32_t grp = 0; grp < dn_n_grps; ++grp) {
                    const uint32_t s_id = grp * num_cores + c;
                    uint8_t dn_tags_buf[8] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights, cfg.tag_weights, cfg.tag_weights};
                    uint64_t dn_bases_buf[8] = {
                        cfg.offset_packed_swiglu + static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size * 2ULL,
                        cfg.offset_packed_out +
                            (static_cast<uint64_t>(bk.row_offset) * H + grp * dn_grp_n) * 2ULL,
                        dsl.w0_base + static_cast<uint64_t>(s_id) * dsl.w0_slice_stride + e * dsl.w0_exp_stride,
                        dsl.w1_base + static_cast<uint64_t>(s_id) * dsl.w1_slice_stride + e * dsl.w1_exp_stride,
                        dsl.q_base + static_cast<uint64_t>(s_id) * dsl.q_slice_stride + e * dsl.q_exp_stride,
                    };
                    if (cfg.has_down_exps_bias) {
                        dn_tags_buf[5] = cfg.tag_exps_bias;
                        dn_bases_buf[5] = cfg.offset_down_exps_bias + e * static_cast<uint64_t>(H) * 4ULL +
                                          static_cast<uint64_t>(grp) * dn_grp_n * 4ULL;
                    }
                    st.append_template(down_tpls[bi]->cores[c], dn_tags_buf, dn_bases_buf);
                }
            } else if (cfg.down_bits == 16u) {
                uint8_t dn_tags_buf[6] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights};
                uint64_t dn_bases_buf[6] = {
                    cfg.offset_packed_swiglu + static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size * 2ULL,
                    cfg.offset_packed_out + static_cast<uint64_t>(bk.row_offset) * H * 2ULL,
                    cfg.base_down_w + e * cfg.stride_down,
                };
                if (cfg.has_down_exps_bias) {
                    dn_tags_buf[3] = cfg.tag_exps_bias;
                    dn_bases_buf[3] = cfg.offset_down_exps_bias + e * static_cast<uint64_t>(H) * 4ULL;
                }
                st.append_template(down_tpls[bi]->cores[c], dn_tags_buf, dn_bases_buf);
            } else {
                uint8_t dn_tags_buf[6] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights, cfg.tag_weights};
                uint64_t dn_bases_buf[6] = {
                    cfg.offset_packed_swiglu + static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size * 2ULL,
                    cfg.offset_packed_out + static_cast<uint64_t>(bk.row_offset) * H * 2ULL,
                    cfg.base_down_w + e * cfg.stride_down,
                    cfg.base_down_q + e * cfg.stride_down,
                };
                if (cfg.has_down_exps_bias) {
                    dn_tags_buf[4] = cfg.tag_exps_bias;
                    dn_bases_buf[4] = cfg.offset_down_exps_bias + e * static_cast<uint64_t>(H) * 4ULL;
                }
                st.append_template(down_tpls[bi]->cores[c], dn_tags_buf, dn_bases_buf);
            }
            if (do_overlap_c2c && c2c_total_slots > 0u) {
                ++c2c_slot_idx;
                const uint32_t target_done = static_cast<uint32_t>(
                    (static_cast<uint64_t>(c2c_slot_idx) * c2c_n_chunks) / c2c_total_slots);
                while (c2c_next_k < target_done) c2c_finish_and_advance();
            }
        }
        if (do_overlap_c2c) {
            while (c2c_next_k < c2c_n_chunks) c2c_finish_and_advance();
        }
        if (sh_down_tpl) {
            const uint64_t sh_dn_bases[4] = {
                cfg.offset_shexp_swiglu,
                cfg.offset_shexp_out,
                cfg.offset_shexp_down_w,
                cfg.offset_shexp_down_q,
            };
            st.append_template(sh_down_tpl->cores[c], sh_dn_tags, sh_dn_bases);
        }
        // Stage 4: FP32 Weighted Scatter-Reduce + Shared Expert + ResidualAdd2
        if (cfg.emit_stage4_scatter) {
            emit_core_barrier(msg_after_down);
            const uint32_t mb = m_start[c];
            const uint32_t ml = m_len[c];
            std::array<uint8_t, ArDesc::kSize> ar_tmp{};

            if (use_batched_s4) {
                // Batched N<=64 64-Lane Vectorized Double-Buffered Scatter-Reduce:
                // 64x fewer BDC commands + contiguous hidden/shexp/out DMAs + overlapped S2L/L2S!
                const uint32_t n_terms = route.top_k + (cfg.has_shared_expert ? 1u : 0u);
                uint32_t blk_idx = 0;
                uint32_t prev_mb = 0;
                const BatchedS4Raw* prev_br = nullptr;

                for (uint32_t lm = 0; lm < ml; lm += s4_nb, ++blk_idx) {
                    const uint32_t cur_nb = std::min(s4_nb, ml - lm);
                    const BatchedS4Raw& br = (cur_nb == s4_nb) ? bs4_full : bs4_tail[c];
                    const uint32_t m_abs = mb + lm;
                    const uint64_t h_off = static_cast<uint64_t>(m_abs) * H * 2ULL;
                    const uint32_t out_slot = blk_idx & 1u;

                    auto load_term_batch = [&](uint32_t term_idx, uint32_t buf) {
                        if (term_idx < route.top_k) {
                            if (cfg.offset_scatter_t != UINT64_MAX && H <= UINT16_MAX) {
                                // Distribute each row over the same 16 local lanes
                                // as the scalar path. Reduction order is unchanged.
                                DmaGatherDesc d;
                                d.src_data_format = DmaFormat::Bf16;
                                d.src_csize = d.dst_csize = kNpuNum;
                                d.src_cstride = w_lane;
                                d.src_hstride = static_cast<uint16_t>(H);
                                d.src_hsize = P;
                                d.src_wsize = d.dst_wsize = static_cast<uint16_t>(w_lane);
                                d.dst_hsize = d.index_hsize = cur_nb;
                                d.dst_cstride = cur_nb * w_lane_bf_eu;
                                d.dst_hstride = static_cast<uint16_t>(w_lane_bf_eu);
                                d.index_cstride = cur_nb;
                                d.src_addr = make_tagged_addr(cfg.tag_act, cfg.offset_packed_out);
                                d.dst_addr = make_lmem_dma_addr(br.v_tmpbf[buf]);
                                d.index_addr = make_tagged_addr(cfg.tag_act,
                                    cfg.offset_scatter_t + (uint64_t(term_idx) * cfg.M + m_abs) * 4);
                                st.emit_dma_gather(d);
                            } else {
                                dma_tmp = br.s2l_row[buf];
                                for (uint32_t r = 0; r < cur_nb; ++r) {
                                    const uint32_t p =
                                        route.scatter_pos[static_cast<size_t>(m_abs + r) * route.top_k + term_idx];
                                    patch_dma_addr64(dma_tmp.data(), false,
                                                     make_tagged_addr(cfg.tag_act,
                                                                      cfg.offset_packed_out +
                                                                          static_cast<uint64_t>(p) * H * 2ULL));
                                    patch_dma_addr64(dma_tmp.data(), true,
                                                     make_lmem_dma_addr(br.v_tmpbf[buf] + r * w_lane_bf_bytes));
                                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                                }
                            }
                            dma_tmp = br.s2l_w[buf];
                            patch_dma_addr64(dma_tmp.data(), false,
                                             make_tagged_addr(cfg.tag_act,
                                                              cfg.offset_routing_w_t +
                                                                  (static_cast<uint64_t>(term_idx) * cfg.M + m_abs) * 4ULL));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        } else {
                            dma_tmp = br.s2l_blk[buf];
                            patch_dma_addr64(dma_tmp.data(), false,
                                             make_tagged_addr(cfg.tag_act, cfg.offset_shexp_out + h_off));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                            if (cfg.has_shared_gate) {
                                dma_tmp = br.s2l_w[buf];
                                patch_dma_addr64(dma_tmp.data(), false,
                                                 make_tagged_addr(cfg.tag_act,
                                                                  cfg.offset_shexp_gate_f +
                                                                      static_cast<uint64_t>(m_abs) * 4ULL));
                                st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                            }
                        }
                    };

                    if (cfg.fuse_residual_add) {
                        dma_tmp = br.s2l_blk[0];
                        patch_dma_addr64(dma_tmp.data(), false,
                                         make_tagged_addr(cfg.tag_act, cfg.offset_hidden + h_off));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        st.parallel_begin();
                        load_term_batch(0, 1);
                        if (prev_br != nullptr) {
                            dma_tmp = prev_br->l2s_out[(blk_idx - 1u) & 1u];
                            patch_dma_addr64(dma_tmp.data(), true,
                                             make_tagged_addr(cfg.tag_act,
                                                              cfg.offset_hidden +
                                                                  static_cast<uint64_t>(prev_mb) * H * 2ULL));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        }
                        st.emit_raw_bdc_dep(br.cast_bf_to_acc[0].data(), ArDesc::kSize);
                        st.parallel_end();
                    } else {
                        st.parallel_begin();
                        load_term_batch(0, 1);
                        if (prev_br != nullptr) {
                            dma_tmp = prev_br->l2s_out[(blk_idx - 1u) & 1u];
                            patch_dma_addr64(dma_tmp.data(), true,
                                             make_tagged_addr(cfg.tag_act,
                                                              cfg.offset_hidden +
                                                                  static_cast<uint64_t>(prev_mb) * H * 2ULL));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        }
                        st.emit_raw_bdc_dep(br.zero_acc.data(), ArDesc::kSize);
                        st.parallel_end();
                    }

                    for (uint32_t ti = 0; ti < n_terms; ++ti) {
                        const uint32_t cur_buf = (ti + 1u) & 1u;
                        const uint32_t nxt_buf = ti & 1u;

                        st.parallel_begin();
                        if (ti + 1u < n_terms) {
                            load_term_batch(ti + 1u, nxt_buf);
                        }
                        st.emit_raw_bdc_dep(br.cast_bf_to_tmp[cur_buf].data(), ArDesc::kSize);
                        if (ti < route.top_k || cfg.has_shared_gate) {
                            st.emit_raw_bdc_dep(br.lbc_w[cur_buf].data(), CwBcDesc::kSize);
                            st.emit_raw_bdc_dep(br.mul_tmp_w[cur_buf].data(), ArDesc::kSize);
                        }
                        st.emit_raw_bdc_dep(br.add_acc_tmp.data(), ArDesc::kSize);
                        st.parallel_end();
                    }
                    st.emit_raw_bdc_dep(br.cast_acc_to_out[out_slot].data(), ArDesc::kSize);
                    prev_mb = m_abs;
                    prev_br = &br;
                }
                if (prev_br != nullptr) {
                    dma_tmp = prev_br->l2s_out[(blk_idx - 1u) & 1u];
                    patch_dma_addr64(dma_tmp.data(), true,
                                     make_tagged_addr(cfg.tag_act,
                                                      cfg.offset_hidden +
                                                          static_cast<uint64_t>(prev_mb) * H * 2ULL));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                }
            } else if (use_vec_s4) {
                // 64-Lane Vectorized Double-Buffered Scatter-Reduce (16 lanes/core × 4 cores!)
                // Overlaps S2L(k+1) with 16-lane Cast+Mul+Add(k), AND overlaps L2S(m-1) with token m!
                const uint32_t n_terms = route.top_k + (cfg.has_shared_expert ? 1u : 0u);
                ar_tmp = vs4.mul_tmp_const;
                for (uint32_t lm = 0; lm < ml; ++lm) {
                    const uint32_t m = mb + lm;
                    const uint64_t h_off = static_cast<uint64_t>(m) * H * 2ULL;
                    const uint32_t out_slot = lm & 1u;

                    // Prologue for token m: load hidden (if residual) + optional shexp_gate_f + term 0
                    auto load_term = [&](uint32_t term_idx, uint32_t buf) {
                        dma_tmp = vs4.s2l_tmp[buf];
                        if (term_idx < route.top_k) {
                            const uint32_t p = route.scatter_pos[static_cast<size_t>(m) * route.top_k + term_idx];
                            patch_dma_addr64(dma_tmp.data(), false,
                                             make_tagged_addr(cfg.tag_act,
                                                              cfg.offset_packed_out + static_cast<uint64_t>(p) * H * 2ULL));
                        } else {
                            patch_dma_addr64(dma_tmp.data(), false,
                                             make_tagged_addr(cfg.tag_act, cfg.offset_shexp_out + h_off));
                        }
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    };

                    if (cfg.has_shared_expert && cfg.has_shared_gate) {
                        dma_tmp = vs4.s2l_sg;
                        patch_dma_addr64(dma_tmp.data(), false,
                                         make_tagged_addr(cfg.tag_act,
                                                          cfg.offset_shexp_gate_f + static_cast<uint64_t>(m) * 4ULL));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    }
                    if (cfg.fuse_residual_add) {
                        dma_tmp = vs4.s2l_tmp[0];
                        patch_dma_addr64(dma_tmp.data(), false,
                                         make_tagged_addr(cfg.tag_act, cfg.offset_hidden + h_off));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        // Overlap casting hidden -> acc_f with loading term 0 into buf 1 + storing prev token!
                        st.parallel_begin();
                        load_term(0, 1);
                        if (lm > 0) {
                            dma_tmp = vs4.l2s_out[(lm - 1) & 1u];
                            patch_dma_addr64(dma_tmp.data(), true,
                                             make_tagged_addr(cfg.tag_act,
                                                              cfg.offset_hidden + static_cast<uint64_t>(m - 1) * H * 2ULL));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        }
                        st.emit_raw_bdc_dep(vs4.cast_bf_to_acc[0].data(), ArDesc::kSize);
                        if (cfg.has_shared_expert && cfg.has_shared_gate) {
                            st.emit_raw_bdc_dep(vs4.lbc_sg.data(), CwBcDesc::kSize);
                        }
                        st.parallel_end();
                    } else {
                        st.parallel_begin();
                        load_term(0, 1);
                        if (lm > 0) {
                            dma_tmp = vs4.l2s_out[(lm - 1) & 1u];
                            patch_dma_addr64(dma_tmp.data(), true,
                                             make_tagged_addr(cfg.tag_act,
                                                              cfg.offset_hidden + static_cast<uint64_t>(m - 1) * H * 2ULL));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        }
                        st.emit_raw_bdc_dep(vs4.zero_acc.data(), ArDesc::kSize);
                        if (cfg.has_shared_expert && cfg.has_shared_gate) {
                            st.emit_raw_bdc_dep(vs4.lbc_sg.data(), CwBcDesc::kSize);
                        }
                        st.parallel_end();
                    }

                    // Double-buffered ping-pong over all (top_k [+ shared]) terms!
                    for (uint32_t ti = 0; ti < n_terms; ++ti) {
                        const uint32_t cur_buf = (ti + 1u) & 1u;
                        const uint32_t nxt_buf = ti & 1u;

                        st.parallel_begin();
                        if (ti + 1u < n_terms) {
                            load_term(ti + 1u, nxt_buf);
                        }
                        st.emit_raw_bdc_dep(vs4.cast_bf_to_tmp[cur_buf].data(), ArDesc::kSize);
                        if (ti < route.top_k) {
                            const uint32_t wk_bits =
                                f32_bits(route.expert_weights[static_cast<size_t>(m) * route.top_k + ti]);
                            std::memcpy(ar_tmp.data() + 28u, &wk_bits, sizeof(wk_bits));
                            st.emit_raw_bdc_dep(ar_tmp.data(), ArDesc::kSize);
                        } else if (cfg.has_shared_gate) {
                            st.emit_raw_bdc_dep(vs4.mul_tmp_sg.data(), ArDesc::kSize);
                        }
                        st.emit_raw_bdc_dep(vs4.add_acc_tmp.data(), ArDesc::kSize);
                        st.parallel_end();
                    }
                    st.emit_raw_bdc_dep(vs4.cast_acc_to_out[out_slot].data(), ArDesc::kSize);
                }
                if (ml > 0) {
                    const uint32_t last_m = mb + ml - 1u;
                    dma_tmp = vs4.l2s_out[(ml - 1u) & 1u];
                    patch_dma_addr64(dma_tmp.data(), true,
                                     make_tagged_addr(cfg.tag_act,
                                                      cfg.offset_hidden + static_cast<uint64_t>(last_m) * H * 2ULL));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                }
            } else {
                // Legacy Lane-0 Scatter-Reduce (kept for A/B ablation)
                for (uint32_t lm = 0; lm < ml; ++lm) {
                    const uint32_t m = mb + lm;
                    if (cfg.has_shared_expert && cfg.has_shared_gate) {
                        dma_tmp = s4_sg_s2l;
                        patch_dma_addr64(dma_tmp.data(), false,
                                         make_tagged_addr(cfg.tag_act,
                                                          cfg.offset_shexp_gate_f + static_cast<uint64_t>(m) * 4ULL));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    }
                    for (const auto& tr : s4_tiles) {
                        const uint64_t h_off = (static_cast<uint64_t>(m) * H + tr.w_off) * 2ULL;

                        if (cfg.fuse_residual_add) {
                            dma_tmp = tr.s2l_bf;
                            patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_act, cfg.offset_hidden + h_off));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                            st.emit_raw_bdc_dep(tr.cast_bf_to_acc.data(), ArDesc::kSize);
                        } else {
                            st.emit_raw_bdc_dep(tr.zero_acc.data(), ArDesc::kSize);
                        }

                        dma_tmp = tr.s2l_bf;
                        ar_tmp = tr.mul_tmp_const;
                        for (uint32_t k = 0; k < route.top_k; ++k) {
                            const uint32_t p = route.scatter_pos[static_cast<size_t>(m) * route.top_k + k];
                            const uint32_t wk_bits = f32_bits(route.expert_weights[static_cast<size_t>(m) * route.top_k + k]);
                            const uint64_t p_off = (static_cast<uint64_t>(p) * H + tr.w_off) * 2ULL;
                            patch_dma_addr64(dma_tmp.data(), false,
                                             make_tagged_addr(cfg.tag_act, cfg.offset_packed_out + p_off));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                            st.emit_raw_bdc_dep(tr.cast_bf_to_tmp.data(), ArDesc::kSize);
                            std::memcpy(ar_tmp.data() + 28u, &wk_bits, sizeof(wk_bits));
                            st.emit_raw_bdc_dep(ar_tmp.data(), ArDesc::kSize);
                            st.emit_raw_bdc_dep(tr.add_acc_tmp.data(), ArDesc::kSize);
                        }

                        if (cfg.has_shared_expert) {
                            dma_tmp = tr.s2l_bf;
                            patch_dma_addr64(dma_tmp.data(), false,
                                             make_tagged_addr(cfg.tag_act, cfg.offset_shexp_out + h_off));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                            st.emit_raw_bdc_dep(tr.cast_bf_to_tmp.data(), ArDesc::kSize);
                            if (cfg.has_shared_gate) {
                                st.emit_raw_bdc_dep(tr.mul_tmp_sg.data(), ArDesc::kSize);
                            }
                            st.emit_raw_bdc_dep(tr.add_acc_tmp.data(), ArDesc::kSize);
                        }

                        st.emit_raw_bdc_dep(tr.cast_acc_to_bf.data(), ArDesc::kSize);
                        dma_tmp = tr.l2s_bf;
                        patch_dma_addr64(dma_tmp.data(), true, make_tagged_addr(cfg.tag_act, cfg.offset_hidden + h_off));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    }
                }
            }
        }

        if (cfg.emit_end_barrier) {
            emit_core_barrier(msg_end);
        }
        if (finalize_in_workers) {
            st.finalize();
            if (do_overlap_c2c && cmd_buf.cdma().cmd_count() > 0u && !cmd_buf.cdma().finalized()) {
                cmd_buf.cdma().finalize();
            }
            if (on_core_finalized) {
                on_core_finalized(c, st.bdc_size(), st.gdma_size());
            }
        }
    };

    if (num_cores > 1u && ((b_end - b_beg) >= 8u || cfg.M >= 16u || finalize_in_workers)) {
        get_moe_4core_pool().run_ncore(num_cores, assemble_core);
    } else {
        for (uint32_t c = 0; c < num_cores; ++c) {
            assemble_core(c);
        }
    }

    return peak_lmem;
}

MoeScratchLayout plan_moe_scratch_layout(uint32_t M,
                                         uint32_t hidden_size,
                                         uint32_t ffn_exp_size,
                                         uint32_t top_k,
                                         uint32_t ffn_shexp_size,
                                         bool reuse_input_rows) {
    MoeScratchLayout l;
    uint64_t cur = 0;
    auto alloc_bytes = [&](size_t bytes) {
        uint64_t off = cur;
        cur += align_up_sz(bytes, 4096u);
        return off;
    };
    const uint64_t P = static_cast<uint64_t>(M) * top_k;
    l.packed_swiglu = alloc_bytes(static_cast<size_t>(P * ffn_exp_size * 2ULL));
    // In bucketed prefill the down projection starts after the SwiGLU fence.
    // It overwrites exactly the rows consumed by this wave, never another
    // wave's input. Decode and CB router scratch have different lifetimes.
    if (!reuse_input_rows) l.packed_in = alloc_bytes(static_cast<size_t>(P * hidden_size * 2ULL));
    const size_t ep_bytes = static_cast<size_t>(kCoreNum) * hidden_size * sizeof(float);
    const size_t pout_bytes = std::max(static_cast<size_t>(P * hidden_size * 2ULL), ep_bytes);
    l.packed_out = alloc_bytes(pout_bytes);
    if (reuse_input_rows) l.packed_in = l.packed_out;
    l.ep_partial = l.packed_out; // Unused during M=1 decode -> safe alias for ExpertParallel partial sum
    if (ffn_shexp_size > 0) {
        l.shexp_swiglu = alloc_bytes(static_cast<size_t>(M) * ffn_shexp_size * 2ULL);
        l.shexp_out = alloc_bytes(static_cast<size_t>(M) * hidden_size * 2ULL);
        l.shexp_gate_f = alloc_bytes(static_cast<size_t>(M) * sizeof(float));
    }
    l.routing_w_t = alloc_bytes(static_cast<size_t>(P) * sizeof(float));
    if (M >= 8u) {
        l.gather_tok = alloc_bytes(static_cast<size_t>(P) * sizeof(uint32_t));
        l.scatter_t = alloc_bytes(static_cast<size_t>(P) * sizeof(uint32_t));
    }
    l.router_scores = alloc_bytes(4096u); // Up to 1024 experts F32
    l.top_idx_eu = alloc_bytes(static_cast<size_t>(std::max<uint32_t>(top_k, 16u)) * kEuBytes);
    l.top_w_eu = alloc_bytes(static_cast<size_t>(std::max<uint32_t>(top_k, 16u)) * kEuBytes);
    l.total_bytes = cur;
    return l;
}

} // namespace cv84x6
