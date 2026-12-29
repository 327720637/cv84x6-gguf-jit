#include "cv84x6/jit_linear_hc.hpp"
#include "bounded_cache.hpp"
#include "cv84x6/gguf.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_ops.hpp"
#include "indexed_load.hpp"
#include "parallel.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace cv84x6 {

namespace {

inline uint32_t align64(uint32_t x) { return align_up(x, 64u); }

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline uint32_t prec_bytes(TiuPrec p) {
    switch (p) {
        case TiuPrec::Int8: return 1u;
        case TiuPrec::Int16:
        case TiuPrec::Bf16: return 2u;
        default: return 4u;
    }
}

inline uint32_t prec_eu_elems(TiuPrec p) {
    return kEuBytes / prec_bytes(p);
}

inline uint32_t lmem_bytes(uint32_t c, uint32_t w, TiuPrec p) {
    const uint32_t b = prec_bytes(p);
    const uint32_t w_eu = align_up(w, kEuBytes / b);
    return align64(div_up(c, kNpuNum) * w_eu * b);
}

inline uint32_t u8_eu_stride(uint32_t w_bytes) {
    return align_up(w_bytes, kEuBytes);
}

inline uint32_t bf16_eu_stride(uint32_t w) {
    return align_up(w, kEuBytes / 2u);
}

inline uint32_t f32_eu_stride(uint32_t w) {
    return align_up(w, kEuBytes / 4u);
}

inline void patch_dma_addr64(uint8_t* desc96, bool is_dst, uint64_t addr45) {
    const size_t off = is_dst ? 0x48u : 0x40u;
    uint64_t v = 0;
    std::memcpy(&v, desc96 + off, 8u);
    v = (v & ~((1ULL << 45) - 1ULL)) | (addr45 & ((1ULL << 45) - 1ULL));
    std::memcpy(desc96 + off, &v, 8u);
}

inline detail::WorkerPool& get_lhc_4core_pool() {
    static detail::WorkerPool pool;
    return pool;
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

DmaTensorDesc make_s2l_scale_zp_row_major(uint32_t tn, uint32_t ng_total,
                                          uint8_t tag_q, uint64_t off_q, uint32_t dst_lmem,
                                          uint16_t sym_zp_bf16 = 0) {
    const bool sym2b = (sym_zp_bf16 != 0);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = sym2b ? DmaFormat::Int16 : DmaFormat::Int32;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tn);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(ng_total);
    d.src_nstride = tn * ng_total;
    d.src_cstride = ng_total;
    d.src_hstride = ng_total;
    d.src_wstride = 1;
    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tn);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(ng_total);
    d.dst_nstride = div_up(tn, kNpuNum) * ng_total;
    d.dst_cstride = ng_total;
    d.dst_hstride = ng_total;
    d.dst_wstride = 1;
    d.src_addr = make_tagged_addr(tag_q, off_q);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_3d_16lane(uint32_t n_rows, uint32_t w_lane, DmaFormat fmt,
                                 uint8_t tag, uint64_t off, uint32_t dst_lmem) {
    const uint32_t eb = (fmt == DmaFormat::Int8) ? 1u
                      : ((fmt == DmaFormat::Bf16 || fmt == DmaFormat::Fp16 || fmt == DmaFormat::Int16) ? 2u : 4u);
    const uint32_t w_eu = align_up(w_lane, kEuBytes / eb);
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
    d.src_addr = make_tagged_addr(tag, off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_l2s_3d_16lane(uint32_t n_rows, uint32_t w_lane, DmaFormat fmt,
                                 uint32_t src_lmem, uint8_t tag, uint64_t off) {
    const uint32_t eb = (fmt == DmaFormat::Int8) ? 1u
                      : ((fmt == DmaFormat::Bf16 || fmt == DmaFormat::Fp16 || fmt == DmaFormat::Int16) ? 2u : 4u);
    const uint32_t w_eu = align_up(w_lane, kEuBytes / eb);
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
    d.src_addr = make_lmem_dma_addr(src_lmem);
    d.dst_addr = make_tagged_addr(tag, off);
    return d;
}

inline uint32_t plane0_k_bytes(uint32_t K, uint32_t bits) {
    return (bits == 8u) ? K : (K / 2u);
}

inline uint32_t plane1_k_bytes(uint32_t K, uint32_t bits) {
    if (bits == 5u) return K / 8u;
    if (bits == 6u) return K / 4u;
    return 0u;
}

void partition_cores(uint32_t total, uint32_t num_cores,
                     uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum],
                     bool prefer_multiple_16 = false) {
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        out_start[c] = 0;
        out_len[c] = 0;
    }
    uint32_t pos = 0;
    if (prefer_multiple_16 && total >= num_cores * kNpuNum) {
        const uint32_t blocks = total / kNpuNum;
        const uint32_t tail = total % kNpuNum;
        const uint32_t base = blocks / num_cores;
        const uint32_t rem = blocks % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            uint32_t len = (base + (c < rem ? 1u : 0u)) * kNpuNum;
            if (c + 1u == num_cores) len += tail;
            out_start[c] = pos;
            out_len[c] = len;
            pos += len;
        }
    } else {
        const uint32_t base = total / num_cores;
        const uint32_t rem = total % num_cores;
        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t len = base + (c < rem ? 1u : 0u);
            out_start[c] = pos;
            out_len[c] = len;
            pos += len;
        }
    }
    assert(pos == total);
}

DmaTensorDesc make_s2l_2d(uint32_t rows, uint32_t cols, uint32_t src_row_stride,
                          DmaFormat fmt, uint8_t tag, uint64_t off, uint32_t dst_lmem) {
    const uint32_t eb = (fmt == DmaFormat::Int8) ? 1u
                      : ((fmt == DmaFormat::Bf16 || fmt == DmaFormat::Fp16 || fmt == DmaFormat::Int16) ? 2u : 4u);
    const uint32_t w_eu = align_up(cols, kEuBytes / eb);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(rows);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(cols);
    d.src_nstride = rows * src_row_stride;
    d.src_cstride = src_row_stride;
    d.src_hstride = src_row_stride;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(rows);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(cols);
    d.dst_nstride = div_up(rows, kNpuNum) * w_eu;
    d.dst_cstride = w_eu;
    d.dst_hstride = w_eu;
    d.dst_wstride = 1;

    d.src_addr = make_tagged_addr(tag, off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_l2s_2d(uint32_t rows, uint32_t cols, uint32_t dst_row_stride,
                          DmaFormat fmt, uint32_t src_lmem, uint8_t tag, uint64_t off) {
    const uint32_t eb = (fmt == DmaFormat::Int8) ? 1u
                      : ((fmt == DmaFormat::Bf16 || fmt == DmaFormat::Fp16 || fmt == DmaFormat::Int16) ? 2u : 4u);
    const uint32_t w_eu = align_up(cols, kEuBytes / eb);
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
    d.dst_nstride = rows * dst_row_stride;
    d.dst_cstride = dst_row_stride;
    d.dst_hstride = dst_row_stride;
    d.dst_wstride = 1;

    d.src_addr = make_lmem_dma_addr(src_lmem);
    d.dst_addr = make_tagged_addr(tag, off);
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
    if (!expert_stride || (expert_stride % 4u) != 0 || expert_stride / 4u > UINT16_MAX ||
        !n_experts || n_experts > UINT16_MAX) {
        throw std::invalid_argument("make_s2l_gather_weight: unrepresentable stride");
    }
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
        d.src_hstride = static_cast<uint16_t>(expert_stride / 4u);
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
        d.src_hstride = static_cast<uint16_t>(expert_stride / 4u);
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
    const bool sym2b = (sym_zp_bf16 != 0u);
    const uint64_t elem_b = sym2b ? 2ULL : 4ULL;
    if (!expert_stride || (expert_stride % elem_b) != 0 || expert_stride / elem_b > UINT16_MAX ||
        !n_experts || n_experts > UINT16_MAX) {
        throw std::invalid_argument("make_s2l_gather_scale: unrepresentable stride");
    }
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
        d.src_hstride = static_cast<uint16_t>(expert_stride / elem_b);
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
        d.src_hstride = static_cast<uint16_t>(expert_stride / elem_b);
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
                   uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t imm_bits) {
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
    a.opd1_addr = imm_bits;
    st.emit_ar(a);
}

void emit_ar_zero_f32(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t dst) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Copy;
    a.tsk_opd_num = 1;
    a.opt_opd0_const = 1;
    a.opt_res0_prec = TiuPrec::Fp32;
    a.opt_opd0_prec = TiuPrec::Fp32;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = 0u;
    st.emit_ar(a);
}

void emit_ar_zero_bf16(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t dst) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Copy;
    a.tsk_opd_num = 1;
    a.opt_opd0_const = 1;
    a.opt_res0_prec = TiuPrec::Bf16;
    a.opt_opd0_prec = TiuPrec::Bf16;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = 0u;
    st.emit_ar(a);
}

void emit_ar_bcast_w(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t col_c1) {
    const uint32_t eu = prec_eu_elems(prec);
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
    a.opd1_addr = col_c1;
    a.opd1_c_str = eu;
    a.opd1_h_str = 0;
    a.opd1_w_str = 0;
    st.emit_ar(a);
}

void emit_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t row_bc) {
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
    a.opd1_addr = row_bc;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

void emit_ar_bcast_cw(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                      uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t sc_bc) {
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
    a.opd1_addr = sc_bc;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = 0;
    a.opd1_w_str = 0;
    st.emit_ar(a);
}

void emit_ar_outer_mul(CoreCmdStream& st, TiuPrec prec,
                       uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t col_c1, uint32_t row_1w_bc) {
    const uint32_t eu = prec_eu_elems(prec);
    const uint32_t slices = div_up(c, kNpuNum);
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Mul;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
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

void emit_ar_outer_sub(CoreCmdStream& st, TiuPrec prec,
                       uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t col_c1, uint32_t row_1w_bc) {
    const uint32_t eu = prec_eu_elems(prec);
    const uint32_t slices = div_up(c, kNpuNum);
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Sub;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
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

void emit_ar_rev_bcast_cw_sub(CoreCmdStream& st, TiuPrec prec,
                              uint32_t c, uint32_t w,
                              uint32_t dst, uint32_t sc_bc, uint32_t s1) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Sub;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd0_str = ShortStride::UserStride;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = sc_bc;
    a.opd1_addr = s1;
    a.opd0_n_str = 0;
    a.opd0_c_str = 0;
    a.opd0_h_str = 0;
    a.opd0_w_str = 0;
    st.emit_ar(a);
}

void emit_lane_bcast(CoreCmdStream& st, TiuPrec prec, uint32_t w, uint32_t dst_bc, uint32_t src_lane0) {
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

void emit_wc_ts_2d(CoreCmdStream& st, TiuPrec prec, uint32_t dst_c, uint32_t dst_w,
                   uint32_t dst, uint32_t src) {
    CwBcDesc d;
    d.tsk_eu_typ = CwBcEuType::WcTs;
    d.opt_res0_prec = prec;
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(dst_c);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(dst_w);
    d.opd0_c = static_cast<uint16_t>(dst_w);
    d.opd0_w = static_cast<uint16_t>(dst_c);
    d.res0_addr = dst;
    d.opd0_addr = src;
    st.emit_cw_bc(d);
}

void emit_reduce_w(CoreCmdStream& st, ReduceEuType op, TiuPrec prec,
                   uint32_t c, uint32_t w, uint32_t dst_c1, uint32_t src_cw) {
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
    r.res0_addr = dst_c1;
    r.opd0_addr = src_cw;
    st.emit_reduce(r);
}

void emit_rsqrt_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    SfuDesc s;
    s.tsk_eu_typ = SfuEuType::Rsqrt;
    s.opt_res0_prec = TiuPrec::Fp32;
    s.opt_opd0_prec = TiuPrec::Fp32;
    s.res0_n = 1;
    s.res0_c = static_cast<uint16_t>(c);
    s.res0_h = 1;
    s.res0_w = static_cast<uint16_t>(w);
    s.res0_addr = dst;
    s.opd0_addr = src;
    st.emit_sfu(s);
}

Mm2Desc make_mm2(Mm2EuType typ, uint32_t res_c, uint32_t res_w,
                 uint32_t opd1_c, uint32_t opd1_w,
                 uint32_t opd0_addr, uint32_t opd1_addr, uint32_t res0_addr,
                 TiuPrec res_prec = TiuPrec::Fp32, bool accum = false) {
    Mm2Desc d;
    d.tsk_eu_typ = typ;
    d.opt_opd0_prec = TiuPrec::Bf16;
    d.opt_opd1_prec = TiuPrec::Bf16;
    d.opt_res0_prec = res_prec;
    d.opt_opd2_prec = TiuPrec::Fp32;
    d.opt_opd0_sign = 1;
    d.opt_opd1_sign = 1;
    d.opt_res0_sign = 1;
    d.opt_opd2_const = 1;
    d.opt_opd5_const = 1;
    d.opt_res_add = accum ? 1 : 0;
    d.res0_c = static_cast<uint16_t>(res_c);
    d.res0_w = static_cast<uint16_t>(res_w);
    d.opd1_c = static_cast<uint16_t>(opd1_c);
    d.opd1_w = static_cast<uint16_t>(opd1_w);
    d.opd0_addr = opd0_addr;
    d.opd1_addr = opd1_addr;
    d.res0_addr = res0_addr;
    return d;
}

// Fast signed-INT8 MXFP4 online dequantization helper (saves 3 full [tn, tk] INT8 passes
// + 1 [tn, ng] INT32 Or pass vs unsigned+zp=12 decode while remaining bit-exact!).
void emit_dequant_weight_tile_lhc(CoreCmdStream& st, uint32_t tn, uint32_t tk,
                                  uint32_t group_size, uint32_t weight_bits, bool weight_signed,
                                  uint32_t w_lo_lmem, uint32_t w_hi_lmem, uint32_t u8_q_lmem,
                                  uint32_t q_lmem, uint32_t dq_lmem, uint16_t sym_zp_bf16) {
    if (!is_mxfp4_weight(weight_bits, sym_zp_bf16)) {
        emit_dequant_weight_tile_lmem(st, tn, tk, group_size, weight_bits, weight_signed,
                                      w_lo_lmem, w_hi_lmem, u8_q_lmem, q_lmem, dq_lmem, sym_zp_bf16);
        return;
    }
    assert(group_size == 32u && (tk % 32u) == 0);
    auto emit_u8_const_strided = [&](ArEuType op, uint32_t h, uint32_t w,
                                     uint32_t dst, uint32_t dst_cstr, uint32_t dst_hstr,
                                     uint32_t src, uint32_t src_cstr, uint32_t src_hstr,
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
        a.res0_c_str = dst_cstr;
        a.res0_h_str = dst_hstr;
        a.res0_w_str = 1;
        a.opd0_c_str = src_cstr;
        a.opd0_h_str = src_hstr;
        a.opd0_w_str = 1;
        a.res0_addr = dst;
        a.opd0_addr = src;
        a.opd1_addr = imm;
        st.emit_ar(a);
    };
    const uint32_t s0_cstr = u8_eu_stride(tk / 2u);
    emit_u8_const_strided(ArEuType::And, tk / 32u, 16u,
                          u8_q_lmem, tk, 32u,
                          w_lo_lmem, s0_cstr, 16u, 0x0fu, false);
    emit_u8_const_strided(ArEuType::LogicShift, tk / 32u, 16u,
                          u8_q_lmem + 16u, tk, 32u,
                          w_lo_lmem, s0_cstr, 16u, static_cast<uint8_t>(-4), true);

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

    // mag = {0,1,2,3,4,6,8,12} from m = u & 7
    emit_i8_imm(ArEuType::And, t1, u8_q_lmem, 7u);
    emit_i8_imm(ArEuType::Max, t2, t1, 4u);
    emit_i8_imm(ArEuType::Sub, t2, t2, 4u);
    emit_i8_bin(ArEuType::Add, t1, t1, t2);
    emit_i8_imm(ArEuType::Max, t2, t1, 8u);
    emit_i8_imm(ArEuType::Sub, t2, t2, 8u);
    emit_i8_bin(ArEuType::Add, t1, t1, t2);

    // Signed INT8 in [-12..+12] via 4 ops:
    //   p = (u >> 3) - 1  => 0xFF (-1) if u < 8 (pos), 0x00 (0) if u >= 8 (neg)
    //   s8 = p - (mag ^ p) => (-1) - (~mag) = +mag if pos, 0 - mag = -mag if neg!
    emit_i8_imm(ArEuType::LogicShift, t2, u8_q_lmem, static_cast<uint8_t>(-3), false, true);
    emit_i8_imm(ArEuType::Sub, t2, t2, 1u, true);
    emit_i8_bin(ArEuType::Xor, t1, t1, t2, false);
    emit_i8_bin(ArEuType::Sub, u8_q_lmem, t2, t1, true);

    // Expand 2B scale_bf16 -> 4B (scale_bf16 << 16 | 0x0000) in 2 ops (zp = 0.0f!)
    const uint32_t ng = tk / group_size;
    const bool use_align_eu = ((ng % 16u) == 0);
    const ShortStride str_mode = use_align_eu ? ShortStride::AlignEu : ShortStride::UserStride;
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::Cast;
        a.tsk_opd_num = 1;
        a.opt_res0_prec = TiuPrec::Int32;
        a.opt_opd0_prec = TiuPrec::Int16;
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
    {
        ArDesc a;
        a.tsk_eu_typ = ArEuType::LogicShift;
        a.tsk_opd_num = 2;
        a.opt_opd1_const = 1;
        a.opt_res0_prec = TiuPrec::Int32;
        a.opt_opd0_prec = TiuPrec::Int32;
        a.opt_opd1_prec = TiuPrec::Int8;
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
    RqDqDesc dq;
    dq.cmd_short = 1;
    dq.tsk_typ = 4;
    dq.tsk_eu_typ = RqDqEuType::Dq2;
    dq.opt_opd0_prec = TiuPrec::Int8;
    dq.opt_opd0_sign = 1;
    dq.opt_res0_prec = TiuPrec::Bf16;
    dq.opt_res0_sign = 1;
    dq.opd2_n_str = RqDqDesc::encode_dq2_gsize(group_size);
    dq.res0_n = 1;
    dq.res0_c = static_cast<uint16_t>(tn);
    dq.res0_h = 1;
    dq.res0_w = static_cast<uint16_t>(tk);
    dq.opd0_addr = u8_q_lmem;
    dq.opd1_addr = q_lmem;
    dq.res0_addr = dq_lmem;
    st.emit_rq_dq(dq);
}

} // namespace

// ============================================================================
// 2. Soft-Capped Squared ReLU Helper & 4-Core Emitter
// ============================================================================

void emit_lmem_fp32_relu_sqr_to_bf16(CoreCmdStream& st, uint32_t c, uint32_t w,
                                     float cap_limit, uint32_t x_f32, uint32_t out_bf16,
                                     uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    if (cap_limit > 0.0f) {
        // y = max(cap_limit * tanh(x / cap_limit), 0)^2
        // Note: tanh is odd and strictly increasing, so relu(cap * tanh(x/cap)) == cap * tanh(relu(x)/cap).
        // Applying Max(x, 0) first also keeps tanh inputs >= 0 and matches exact upstream semantics!
        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c, w, x_f32, x_f32, f32_bits(0.0f));
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, f32_bits(1.0f / cap_limit));
        emit_lmem_fp32_tanh(st, c, w, x_f32, x_f32, t0, t1, t2, t3);
        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, f32_bits(cap_limit));
    } else {
        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c, w, x_f32, x_f32, f32_bits(0.0f));
    }
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, x_f32, x_f32, x_f32);
    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, c, w, out_bf16, x_f32);
}

uint32_t emit_relu_sqr_4core(MultiCoreCmdBuffer& cmd_buf, const ReluSqrConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0) {
        throw std::invalid_argument("ReluSqrConfig: M and N must be > 0");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(cfg.N, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);

    // Choose (tm, tn) fitting in 256 KiB/lane: 1 BF16 + 5 FP32 tiles
    uint32_t chosen_tm = 0, chosen_tn = 0, peak = 0;
    for (uint32_t cand_tm : {192u, 128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
        const uint32_t tm = std::min(cfg.M, cand_tm);
        for (uint32_t cand_tn : {1024u, 512u, 256u, 128u, 64u, 32u, 16u}) {
            const uint32_t tn = std::min(max_n, cand_tn);
            const uint32_t tot = lmem_bytes(tm, tn, TiuPrec::Bf16) +
                                 5u * lmem_bytes(tm, tn, TiuPrec::Fp32);
            if (tot <= kLaneSize) {
                chosen_tm = tm;
                chosen_tn = tn;
                peak = tot;
                break;
            }
        }
        if (chosen_tm > 0) break;
    }
    if (chosen_tm == 0) {
        throw std::runtime_error("emit_relu_sqr_4core: LMEM overflow");
    }

    uint32_t cur = 0;
    const uint32_t bf_sz = lmem_bytes(chosen_tm, chosen_tn, TiuPrec::Bf16);
    const uint32_t f_sz = lmem_bytes(chosen_tm, chosen_tn, TiuPrec::Fp32);
    const uint32_t x_bf = cur; cur += bf_sz;
    const uint32_t x_f = cur;  cur += f_sz;
    const uint32_t t0 = cur;   cur += f_sz;
    const uint32_t t1 = cur;   cur += f_sz;
    const uint32_t t2 = cur;   cur += f_sz;
    const uint32_t t3 = cur;   cur += f_sz;
    assert(cur == peak);

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t my_n = n_len[c];
        if (my_n == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t m0 = 0; m0 < cfg.M; m0 += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, cfg.M - m0);
            for (uint32_t n0 = 0; n0 < my_n; n0 += chosen_tn) {
                const uint32_t tn = std::min(chosen_tn, my_n - n0);
                const uint64_t off_in = cfg.offset_input +
                                        (static_cast<uint64_t>(m0) * cfg.N + n_start[c] + n0) * 2ULL;
                const uint64_t off_out = cfg.offset_output +
                                         (static_cast<uint64_t>(m0) * cfg.N + n_start[c] + n0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, tn, cfg.N, DmaFormat::Bf16, cfg.tag_input, off_in, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tn, x_f, x_bf);
                emit_lmem_fp32_relu_sqr_to_bf16(st, tm, tn, cfg.cap_limit, x_f, x_bf, t0, t1, t2, t3);
                st.emit_dma_tensor(make_l2s_2d(tm, tn, cfg.N, DmaFormat::Bf16, x_bf, cfg.tag_output, off_out));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak;
}

uint32_t emit_dq2_relu_sqr_4core(MultiCoreCmdBuffer& cmd_buf, const Dq2ReluSqrConfig& cfg) {
    if (cfg.M == 0 || cfg.K == 0 || cfg.N == 0 || cfg.group_size == 0 ||
        (cfg.K % cfg.group_size) != 0 || (cfg.N % kNpuNum) != 0) {
        throw std::invalid_argument("Dq2ReluSqrConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(cfg.N, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);

    const uint32_t p0 = plane0_k_bytes(cfg.K, cfg.weight_bits);
    const uint32_t p1 = plane1_k_bytes(cfg.K, cfg.weight_bits);
    const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(cfg.weight_bits, cfg.sym_zp_bf16);
    const uint32_t ng = cfg.K / cfg.group_size;

    auto calc_lmem = [&](uint32_t tm, uint32_t tn) -> uint32_t {
        uint32_t cur = 0;
        cur += lmem_bytes(tm, cfg.K, TiuPrec::Bf16);
        cur += 2u * lmem_bytes(tn, p0, TiuPrec::Int8);
        if (p1 > 0) cur += 2u * lmem_bytes(tn, p1, TiuPrec::Int8);
        if (needs_u8q) cur += lmem_bytes(tn, cfg.K, TiuPrec::Int8);
        cur += 2u * align64(div_up(tn, kNpuNum) * ng * 4u);
        const uint32_t dq_b = lmem_bytes(tn, cfg.K, TiuPrec::Bf16);
        const uint32_t rf_b = lmem_bytes(tn, tm, TiuPrec::Fp32);
        cur += std::max(dq_b, 5u * rf_b);
        cur += lmem_bytes(tn, tm, TiuPrec::Bf16);
        cur += 2u * lmem_bytes(tm, tn, TiuPrec::Bf16);
        return cur;
    };

    uint32_t chosen_tm = 0, chosen_tn = 0, peak = 0;
    const std::vector<uint32_t> tm_cands = (cfg.M == 1u)
        ? std::vector<uint32_t>{1u}
        : std::vector<uint32_t>{128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u};
    const std::vector<uint32_t> tn_cands = {256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u};
    for (uint32_t ctm : tm_cands) {
        const uint32_t tm = std::min(cfg.M, ctm);
        for (uint32_t ctn : tn_cands) {
            const uint32_t tn = std::min(max_n, ctn);
            if (tn == 0 || (tn % kNpuNum) != 0) continue;
            const uint32_t sz = calc_lmem(tm, tn);
            if (sz <= kLaneSize) {
                chosen_tm = tm;
                chosen_tn = tn;
                peak = sz;
                break;
            }
        }
        if (chosen_tm > 0) break;
    }

    if (chosen_tm == 0) {
        Dq2MatMulConfig mm;
        mm.M = cfg.M; mm.K = cfg.K; mm.N = cfg.N;
        mm.group_size = cfg.group_size; mm.weight_bits = cfg.weight_bits;
        mm.sym_zp_bf16 = cfg.sym_zp_bf16;
        mm.tag_input = cfg.tag_input; mm.offset_input = cfg.offset_input;
        mm.tag_output = cfg.tag_output; mm.offset_output = cfg.offset_output;
        mm.tag_weight = cfg.tag_weight; mm.tag_scale_zp = cfg.tag_scale_zp;
        mm.offset_weight = cfg.offset_weight; mm.offset_weight_hi = cfg.offset_weight_hi;
        mm.offset_scale_zp = cfg.offset_scale_zp;
        mm.emit_barriers = true;
        mm.start_msg_id = cfg.barrier_msg_id;
        mm.end_msg_id = static_cast<uint16_t>(0x18u + ((cfg.barrier_msg_id - 0x18u + 1u) & 0x3Fu));
        uint32_t pk = emit_dq2_matmul_4core(cmd_buf, mm).peak_lmem_bytes_per_lane;
        ReluSqrConfig rc;
        rc.M = cfg.M; rc.N = cfg.N; rc.cap_limit = cfg.cap_limit;
        rc.tag_input = cfg.tag_output; rc.tag_output = cfg.tag_output;
        rc.offset_input = cfg.offset_output; rc.offset_output = cfg.offset_output;
        rc.emit_end_barrier = cfg.emit_end_barrier;
        rc.barrier_msg_id = static_cast<uint16_t>(0x18u + ((cfg.barrier_msg_id - 0x18u + 2u) & 0x3Fu));
        return std::max(pk, emit_relu_sqr_4core(cmd_buf, rc));
    }

    uint32_t cur = 0;
    const uint32_t x_addr = cur; cur += lmem_bytes(chosen_tm, cfg.K, TiuPrec::Bf16);
    const uint32_t w_one = lmem_bytes(chosen_tn, p0, TiuPrec::Int8);
    const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
    uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
    if (p1 > 0) {
        const uint32_t h1 = lmem_bytes(chosen_tn, p1, TiuPrec::Int8);
        whi_addr[0] = cur; cur += h1;
        whi_addr[1] = cur; cur += h1;
    }
    if (needs_u8q) {
        u8q_addr = cur; cur += lmem_bytes(chosen_tn, cfg.K, TiuPrec::Int8);
    }
    const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * ng * 4u);
    const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
    const uint32_t dq_b = lmem_bytes(chosen_tn, cfg.K, TiuPrec::Bf16);
    const uint32_t rf_b = lmem_bytes(chosen_tn, chosen_tm, TiuPrec::Fp32);
    const uint32_t dq_act = cur; cur += std::max(dq_b, 5u * rf_b);
    const uint32_t yt_bf = cur;  cur += lmem_bytes(chosen_tn, chosen_tm, TiuPrec::Bf16);
    const uint32_t y_one = lmem_bytes(chosen_tm, chosen_tn, TiuPrec::Bf16);
    const uint32_t y_out[2] = {cur, cur + y_one}; cur += 2u * y_one;
    assert(cur == peak);

    const uint64_t q_eb = (cfg.sym_zp_bf16 != 0u) ? 2ULL : 4ULL;
    const uint64_t whi_base = (cfg.offset_weight_hi != 0u)
                                  ? cfg.offset_weight_hi
                                  : (cfg.offset_weight + static_cast<uint64_t>(cfg.N) * p0);

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t my_n = n_len[c];
        if (my_n == 0) continue;
        auto& st = cmd_buf.core(c);
        const uint32_t n_tiles = div_up(my_n, chosen_tn);

        for (uint32_t m0 = 0; m0 < cfg.M; m0 += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, cfg.M - m0);
            st.emit_dma_tensor(make_s2l_2d(
                tm, cfg.K, cfg.K, DmaFormat::Bf16, cfg.tag_input,
                cfg.offset_input + static_cast<uint64_t>(m0) * cfg.K * 2ULL, x_addr));

            auto load_tile = [&](uint32_t ti) {
                const uint32_t ln = ti * chosen_tn;
                const uint32_t tn = std::min(chosen_tn, my_n - ln);
                const uint32_t n_abs = n_start[c] + ln;
                const uint32_t buf = ti & 1u;
                st.emit_dma_tensor(make_s2l_2d(
                    tn, p0, p0, DmaFormat::Int8, cfg.tag_weight,
                    cfg.offset_weight + static_cast<uint64_t>(n_abs) * p0, w_addr[buf]));
                if (p1 > 0) {
                    st.emit_dma_tensor(make_s2l_2d(
                        tn, p1, p1, DmaFormat::Int8, cfg.tag_weight,
                        whi_base + static_cast<uint64_t>(n_abs) * p1, whi_addr[buf]));
                }
                st.emit_dma_tensor(make_s2l_scale_zp_row_major(
                    tn, ng, cfg.tag_scale_zp,
                    cfg.offset_scale_zp + static_cast<uint64_t>(n_abs) * ng * q_eb,
                    q_addr[buf], cfg.sym_zp_bf16));
            };
            auto store_tile = [&](uint32_t ti) {
                const uint32_t ln = ti * chosen_tn;
                const uint32_t tn = std::min(chosen_tn, my_n - ln);
                const uint32_t n_abs = n_start[c] + ln;
                const uint32_t buf = ti & 1u;
                st.emit_dma_tensor(make_l2s_2d(
                    tm, tn, cfg.N, DmaFormat::Bf16, y_out[buf], cfg.tag_output,
                    cfg.offset_output + (static_cast<uint64_t>(m0) * cfg.N + n_abs) * 2ULL));
            };

            load_tile(0u);
            for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                const uint32_t ln = ti * chosen_tn;
                const uint32_t tn = std::min(chosen_tn, my_n - ln);
                const uint32_t buf = ti & 1u;
                st.parallel_begin();
                if (ti + 1u < n_tiles) load_tile(ti + 1u);
                if (ti > 0u) store_tile(ti - 1u);
                emit_dequant_weight_tile_lhc(st, tn, cfg.K, cfg.group_size, cfg.weight_bits, false,
                                              w_addr[buf], whi_addr[buf], u8q_addr, q_addr[buf],
                                              dq_act, cfg.sym_zp_bf16);
                st.emit_mm2(make_mm2(Mm2EuType::NT, tn, tm, tm, cfg.K, dq_act, x_addr, yt_bf, TiuPrec::Bf16));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tn, tm, dq_act, yt_bf);
                emit_lmem_fp32_relu_sqr_to_bf16(st, tn, tm, cfg.cap_limit, dq_act, yt_bf,
                                                dq_act + rf_b, dq_act + 2u * rf_b,
                                                dq_act + 3u * rf_b, dq_act + 4u * rf_b);
                emit_wc_ts_2d(st, TiuPrec::Bf16, tm, tn, y_out[buf], yt_bf);
                st.parallel_end();
            }
            store_tile(n_tiles - 1u);
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak;
}

// ============================================================================
// 1. Linear Multi-Stream Hyper-Connections Emitters
// ============================================================================

uint32_t emit_linear_hc_read_rmsnorm_4core(MultiCoreCmdBuffer& cmd_buf,
                                           const LinearHcReadConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 ||
        cfg.n_stream == 0 || cfg.n_stream > kLinearHcMaxStreams) {
        throw std::invalid_argument("LinearHcReadConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t S = cfg.n_stream;
    const float inv_h = 1.0f / static_cast<float>(H);

    // 16-lane vectorized fast path for M == 1 decode on Core 0 (16x TIU throughput, zero extra barriers!)
    if (cfg.M == 1u && cfg.vectorize_m1 && (H % kNpuNum) == 0) {
        const uint32_t h16 = H / kNpuNum;
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t bf_buf = alloc(lmem_bytes(kNpuNum, h16, TiuPrec::Bf16));
        const uint32_t s_f = alloc(lmem_bytes(kNpuNum, h16, TiuPrec::Fp32));
        const uint32_t acc1 = alloc(lmem_bytes(kNpuNum, h16, TiuPrec::Fp32));
        const uint32_t acc2 = cfg.has_second_read ? alloc(lmem_bytes(kNpuNum, h16, TiuPrec::Fp32)) : 0u;
        const uint32_t tmp_f = alloc(lmem_bytes(kNpuNum, h16, TiuPrec::Fp32));
        const uint32_t nw1_16 = alloc(lmem_bytes(kNpuNum, h16, TiuPrec::Fp32));
        const uint32_t nw2_16 = cfg.has_second_read ? alloc(lmem_bytes(kNpuNum, h16, TiuPrec::Fp32)) : 0u;
        const uint32_t red16 = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        const uint32_t red1 = alloc(lmem_bytes(1u, kNpuNum, TiuPrec::Fp32));
        if (cur <= kLaneSize) {
            auto& st = cmd_buf.core(0);
            st.emit_dma_tensor(make_s2l_2d(kNpuNum, h16, h16, DmaFormat::Fp32, cfg.tag_norm_w, cfg.offset_norm_w, nw1_16));
            if (cfg.has_second_read) {
                st.emit_dma_tensor(make_s2l_2d(kNpuNum, h16, h16, DmaFormat::Fp32, cfg.tag_norm_w2, cfg.offset_norm_w2, nw2_16));
            }
            for (uint32_t s = 0; s < S; ++s) {
                const uint64_t s_off = cfg.offset_streams + static_cast<uint64_t>(s) * H * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(kNpuNum, h16, h16, DmaFormat::Bf16, cfg.tag_act, s_off, bf_buf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, h16, s_f, bf_buf);
                if (s == 0u) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, h16, acc1, s_f, f32_bits(cfg.w_read[0]));
                    if (cfg.has_second_read) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, h16, acc2, s_f, f32_bits(cfg.w_read2[0]));
                    }
                } else {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, h16, tmp_f, s_f, f32_bits(cfg.w_read[s]));
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, h16, acc1, acc1, tmp_f);
                    if (cfg.has_second_read) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, h16, tmp_f, s_f, f32_bits(cfg.w_read2[s]));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, h16, acc2, acc2, tmp_f);
                    }
                }
            }
            auto finish_16 = [&](uint32_t x_addr, uint32_t nw_addr, float eps, uint64_t out_off) {
                emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, kNpuNum, h16, red16, x_addr);
                emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, kNpuNum, red1, red16);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, kNpuNum, red1, red1);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, red1, red1, f32_bits(inv_h));
                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, red1, red1, f32_bits(eps));
                emit_rsqrt_fp32(st, 1u, 1u, red1, red1);
                emit_lane_bcast(st, TiuPrec::Fp32, 1u, red16, red1);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, h16, x_addr, x_addr, red16);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, h16, x_addr, x_addr, nw_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, h16, bf_buf, x_addr);
                st.emit_dma_tensor(make_l2s_2d(kNpuNum, h16, h16, DmaFormat::Bf16, bf_buf, cfg.tag_act, out_off));
            };
            finish_16(acc1, nw1_16, cfg.rms_eps, cfg.offset_out);
            if (cfg.has_second_read) {
                finish_16(acc2, nw2_16, cfg.rms_eps2, cfg.offset_out2);
            }
            if (cfg.emit_end_barrier) {
                cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
            }
            return cur;
        }
    }

    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_cores(cfg.M, num_cores, m_start, m_len, /*prefer_multiple_16=*/false);
    const uint32_t max_m = *std::max_element(m_len, m_len + num_cores);

    // Choose tm fitting in 256 KiB/lane:
    //   streams_bf: [tm, H] BF16 (loaded 1 stream at a time)
    //   s_f:        [tm, H] FP32
    //   acc1:       [tm, H] FP32
    //   acc2:       [tm, H] FP32 (if has_second_read)
    //   tmp:        [tm, H] FP32
    //   red:        [tm, 1] FP32
    //   nw0 + nw_bc: [1, H] + [16, H] FP32 (x2 if has_second_read)
    auto calc_lmem = [&](uint32_t tm) -> uint32_t {
        uint32_t cur = 0;
        cur += lmem_bytes(tm, H, TiuPrec::Bf16);
        cur += (cfg.has_second_read ? 4u : 3u) * lmem_bytes(tm, H, TiuPrec::Fp32);
        cur += lmem_bytes(tm, 1u, TiuPrec::Fp32);
        cur += (cfg.has_second_read ? 4u : 2u) * lmem_bytes(1u, H, TiuPrec::Fp32); // nw0 + nw_bc (16 lanes = 1 slice/lane)
        return cur;
    };
    uint32_t chosen_tm = 0;
    for (uint32_t cand : {64u, 48u, 32u, 16u, 8u, 4u, 2u, 1u}) {
        const uint32_t tm = std::min(max_m, cand);
        if (tm > 0 && calc_lmem(tm) <= kLaneSize) {
            chosen_tm = tm;
            break;
        }
    }
    if (chosen_tm == 0) {
        throw std::runtime_error("emit_linear_hc_read_rmsnorm_4core: LMEM overflow");
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_buf = alloc(lmem_bytes(chosen_tm, H, TiuPrec::Bf16));
    const uint32_t s_f = alloc(lmem_bytes(chosen_tm, H, TiuPrec::Fp32));
    const uint32_t acc1 = alloc(lmem_bytes(chosen_tm, H, TiuPrec::Fp32));
    const uint32_t acc2 = cfg.has_second_read ? alloc(lmem_bytes(chosen_tm, H, TiuPrec::Fp32)) : 0u;
    const uint32_t tmp_f = alloc(lmem_bytes(chosen_tm, H, TiuPrec::Fp32));
    const uint32_t red_f = alloc(lmem_bytes(chosen_tm, 1u, TiuPrec::Fp32));
    const uint32_t nw1_0 = alloc(lmem_bytes(1u, H, TiuPrec::Fp32));
    const uint32_t nw1_bc = alloc(lmem_bytes(kNpuNum, H, TiuPrec::Fp32));
    const uint32_t nw2_0 = cfg.has_second_read ? alloc(lmem_bytes(1u, H, TiuPrec::Fp32)) : 0u;
    const uint32_t nw2_bc = cfg.has_second_read ? alloc(lmem_bytes(kNpuNum, H, TiuPrec::Fp32)) : 0u;
    const uint32_t peak = cur;
    assert(peak <= kLaneSize);

    const uint32_t stream_stride = S * H;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t my_m = m_len[c];
        if (my_m == 0) continue;
        auto& st = cmd_buf.core(c);

        st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_norm_w, cfg.offset_norm_w, nw1_0));
        emit_lane_bcast(st, TiuPrec::Fp32, H, nw1_bc, nw1_0);
        if (cfg.has_second_read) {
            st.emit_dma_tensor(make_s2l_2d(1u, H, H, DmaFormat::Fp32, cfg.tag_norm_w2, cfg.offset_norm_w2, nw2_0));
            emit_lane_bcast(st, TiuPrec::Fp32, H, nw2_bc, nw2_0);
        }

        auto finish_rmsnorm = [&](uint32_t tm, uint32_t m_abs, uint32_t x_addr,
                                  uint32_t nw_bc_addr, float eps, uint64_t out_off) {
            emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, tm, H, red_f, x_addr);
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, red_f, red_f, f32_bits(inv_h));
            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, red_f, red_f, f32_bits(eps));
            emit_rsqrt_fp32(st, tm, 1u, red_f, red_f);
            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, x_addr, x_addr, red_f);
            emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, x_addr, x_addr, nw_bc_addr);
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, H, bf_buf, x_addr);
            st.emit_dma_tensor(make_l2s_2d(tm, H, H, DmaFormat::Bf16, bf_buf, cfg.tag_act,
                                           out_off + static_cast<uint64_t>(m_abs) * H * 2ULL));
        };

        for (uint32_t lm = 0; lm < my_m; lm += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, my_m - lm);
            const uint32_t m_abs = m_start[c] + lm;

            for (uint32_t s = 0; s < S; ++s) {
                const uint64_t s_off = cfg.offset_streams +
                                       (static_cast<uint64_t>(m_abs) * stream_stride + s * H) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, H, stream_stride, DmaFormat::Bf16, cfg.tag_act, s_off, bf_buf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, H, s_f, bf_buf);
                if (s == 0) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, acc1, s_f, f32_bits(cfg.w_read[0]));
                    if (cfg.has_second_read) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, acc2, s_f, f32_bits(cfg.w_read2[0]));
                    }
                } else {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f, s_f, f32_bits(cfg.w_read[s]));
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, H, acc1, acc1, tmp_f);
                    if (cfg.has_second_read) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, H, tmp_f, s_f, f32_bits(cfg.w_read2[s]));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, H, acc2, acc2, tmp_f);
                    }
                }
            }
            finish_rmsnorm(tm, m_abs, acc1, nw1_bc, cfg.rms_eps, cfg.offset_out);
            if (cfg.has_second_read) {
                finish_rmsnorm(tm, m_abs, acc2, nw2_bc, cfg.rms_eps2, cfg.offset_out2);
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak;
}

uint32_t emit_linear_hc_write_4core(MultiCoreCmdBuffer& cmd_buf,
                                    const LinearHcWriteConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || (cfg.hidden_size % 16u) != 0 ||
        cfg.n_stream == 0 || cfg.n_stream > kLinearHcMaxStreams) {
        throw std::invalid_argument("LinearHcWriteConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.hidden_size;
    const uint32_t S = cfg.n_stream;
    const uint32_t stream_stride = S * H;

    uint32_t h_start[kCoreNum] = {0}, h_len[kCoreNum] = {0};
    partition_cores(H, num_cores, h_start, h_len, /*prefer_multiple_16=*/true);
    const uint32_t max_h = *std::max_element(h_len, h_len + num_cores);

    // 64-lane vectorized fast path for M == 1 decode across all cores (16x TIU throughput!)
    if (cfg.M == 1u && cfg.vectorize_m1 && (max_h % kNpuNum) == 0) {
        bool all_div16 = true;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if ((h_len[c] % kNpuNum) != 0) all_div16 = false;
        }
        const uint32_t max_w16 = max_h / kNpuNum;
        if (all_div16 && max_w16 > 0u) {
            uint32_t cur = 0;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t bf_buf = alloc(lmem_bytes(kNpuNum, max_w16, TiuPrec::Bf16));
            uint32_t st_f[kLinearHcMaxStreams] = {0};
            for (uint32_t s = 0; s < S; ++s) st_f[s] = alloc(lmem_bytes(kNpuNum, max_w16, TiuPrec::Fp32));
            const uint32_t upd_f = alloc(lmem_bytes(kNpuNum, max_w16, TiuPrec::Fp32));
            const uint32_t acc_f = alloc(lmem_bytes(kNpuNum, max_w16, TiuPrec::Fp32));
            const uint32_t tmp_f = alloc(lmem_bytes(kNpuNum, max_w16, TiuPrec::Fp32));
            if (cur <= kLaneSize) {
                for (uint32_t c = 0; c < num_cores; ++c) {
                    const uint32_t my_h = h_len[c];
                    if (my_h == 0) continue;
                    const uint32_t w16 = my_h / kNpuNum;
                    const uint32_t h_abs = h_start[c];
                    auto& st = cmd_buf.core(c);
                    st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Bf16, cfg.tag_act,
                                                   cfg.offset_update + static_cast<uint64_t>(h_abs) * 2ULL, bf_buf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w16, upd_f, bf_buf);
                    if (cfg.has_second_update) {
                        st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Bf16, cfg.tag_act,
                                                       cfg.offset_update2 + static_cast<uint64_t>(h_abs) * 2ULL, bf_buf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w16, tmp_f, bf_buf);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w16, upd_f, upd_f, tmp_f);
                    }
                    for (uint32_t s = 0; s < S; ++s) {
                        const uint64_t off_in = cfg.offset_streams_in + (static_cast<uint64_t>(s) * H + h_abs) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(kNpuNum, w16, w16, DmaFormat::Bf16, cfg.tag_act, off_in, bf_buf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w16, st_f[s], bf_buf);
                    }
                    for (uint32_t s_out = 0; s_out < S; ++s_out) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w16, acc_f, upd_f,
                                      f32_bits(cfg.w_write[s_out]));
                        for (uint32_t s_in = 0; s_in < S; ++s_in) {
                            const float mv = cfg.mix[s_out * S + s_in];
                            if (mv == 0.0f) continue;
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w16, tmp_f, st_f[s_in],
                                          f32_bits(mv));
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w16, acc_f, acc_f, tmp_f);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w16, bf_buf, acc_f);
                        const uint64_t off_out = cfg.offset_streams_out + (static_cast<uint64_t>(s_out) * H + h_abs) * 2ULL;
                        st.emit_dma_tensor(make_l2s_2d(kNpuNum, w16, w16, DmaFormat::Bf16, bf_buf, cfg.tag_act, off_out));
                    }
                }
                if (cfg.emit_end_barrier) {
                    cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
                }
                return cur;
            }
        }
    }

    // Hold all S input streams [tm, th] FP32 + update [tm, th] FP32 + acc [tm, th] FP32 + tmp + bf_buf
    auto calc_lmem = [&](uint32_t tm, uint32_t th) -> uint32_t {
        return lmem_bytes(tm, th, TiuPrec::Bf16) +
               (S + 3u) * lmem_bytes(tm, th, TiuPrec::Fp32);
    };
    uint32_t chosen_tm = 0, chosen_th = 0;
    for (uint32_t cand_tm : {192u, 128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
        const uint32_t tm = std::min(cfg.M, cand_tm);
        for (uint32_t cand_th : {max_h, 512u, 256u, 128u, 64u, 32u, 16u}) {
            const uint32_t th = std::min(max_h, cand_th);
            if (th > 0 && calc_lmem(tm, th) <= kLaneSize) {
                chosen_tm = tm;
                chosen_th = th;
                break;
            }
        }
        if (chosen_tm > 0) break;
    }
    if (chosen_tm == 0) {
        throw std::runtime_error("emit_linear_hc_write_4core: LMEM overflow");
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_buf = alloc(lmem_bytes(chosen_tm, chosen_th, TiuPrec::Bf16));
    uint32_t st_f[kLinearHcMaxStreams] = {0};
    for (uint32_t s = 0; s < S; ++s) {
        st_f[s] = alloc(lmem_bytes(chosen_tm, chosen_th, TiuPrec::Fp32));
    }
    const uint32_t upd_f = alloc(lmem_bytes(chosen_tm, chosen_th, TiuPrec::Fp32));
    const uint32_t acc_f = alloc(lmem_bytes(chosen_tm, chosen_th, TiuPrec::Fp32));
    const uint32_t tmp_f = alloc(lmem_bytes(chosen_tm, chosen_th, TiuPrec::Fp32));
    const uint32_t peak = cur;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t my_h = h_len[c];
        if (my_h == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t m0 = 0; m0 < cfg.M; m0 += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, cfg.M - m0);
            for (uint32_t lh = 0; lh < my_h; lh += chosen_th) {
                const uint32_t th = std::min(chosen_th, my_h - lh);
                const uint32_t h_abs = h_start[c] + lh;

                // Load update[m0..+tm, h_abs..+th]
                st.emit_dma_tensor(make_s2l_2d(
                    tm, th, H, DmaFormat::Bf16, cfg.tag_act,
                    cfg.offset_update + (static_cast<uint64_t>(m0) * H + h_abs) * 2ULL, bf_buf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, th, upd_f, bf_buf);
                if (cfg.has_second_update) {
                    st.emit_dma_tensor(make_s2l_2d(
                        tm, th, H, DmaFormat::Bf16, cfg.tag_act,
                        cfg.offset_update2 + (static_cast<uint64_t>(m0) * H + h_abs) * 2ULL, bf_buf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, th, tmp_f, bf_buf);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, th, upd_f, upd_f, tmp_f);
                }

                // Load all S streams into LMEM before writing back (in-place safe!)
                for (uint32_t s = 0; s < S; ++s) {
                    const uint64_t off_in = cfg.offset_streams_in +
                                            (static_cast<uint64_t>(m0) * stream_stride + s * H + h_abs) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, th, stream_stride, DmaFormat::Bf16,
                                                   cfg.tag_act, off_in, bf_buf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, th, st_f[s], bf_buf);
                }

                // Compute each output stream s_out
                for (uint32_t s_out = 0; s_out < S; ++s_out) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, th, acc_f, upd_f,
                                  f32_bits(cfg.w_write[s_out]));
                    for (uint32_t s_in = 0; s_in < S; ++s_in) {
                        const float mv = cfg.mix[s_out * S + s_in];
                        if (mv == 0.0f) continue;
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, th, tmp_f, st_f[s_in],
                                      f32_bits(mv));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, th, acc_f, acc_f, tmp_f);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, th, bf_buf, acc_f);
                    const uint64_t off_out = cfg.offset_streams_out +
                                             (static_cast<uint64_t>(m0) * stream_stride + s_out * H + h_abs) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(tm, th, stream_stride, DmaFormat::Bf16,
                                                   bf_buf, cfg.tag_act, off_out));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak;
}

// ============================================================================
// 3. Weighted Lightning Indexer Scoring Emitter
// ============================================================================

uint32_t emit_weighted_indexer_score_4core(MultiCoreCmdBuffer& cmd_buf,
                                           const WeightedIndexerScoreConfig& cfg) {
    if (cfg.M == 0 || cfg.n_kv == 0 || cfg.idx_n_heads == 0 ||
        cfg.idx_head_dim == 0 || (cfg.idx_head_dim % 16u) != 0) {
        throw std::invalid_argument("WeightedIndexerScoreConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t D = cfg.idx_head_dim;
    const uint32_t H = cfg.idx_n_heads;

    uint32_t k_start[kCoreNum] = {0}, k_len[kCoreNum] = {0};
    partition_cores(cfg.n_kv, num_cores, k_start, k_len, /*prefer_multiple_16=*/true);
    const uint32_t max_k = *std::max_element(k_len, k_len + num_cores);

    // Choose (tm, tk) fitting in 256 KiB/lane with hoisted q/w[H] and double-buffered k/mask/acc
    uint32_t chosen_tm = 0, chosen_tk = 0;
    auto calc_lmem = [&](uint32_t tm, uint32_t tk) -> uint32_t {
        uint32_t cur = 0;
        cur += H * align64(lmem_bytes(tm, D, TiuPrec::Bf16));     // q_bf[H]
        cur += align64(lmem_bytes(tm, 1u, TiuPrec::Bf16));        // w_bf_tmp
        cur += H * align64(lmem_bytes(tm, 1u, TiuPrec::Fp32));    // w_col[H]
        cur += 2u * align64(lmem_bytes(tk, D, TiuPrec::Bf16));    // k_bf[2]
        cur += 2u * align64(lmem_bytes(tm, tk, TiuPrec::Fp32));   // mask_f[2]
        cur += 2u * align64(lmem_bytes(tm, tk, TiuPrec::Fp32));   // acc_f[2]
        cur += align64(lmem_bytes(tm, tk, TiuPrec::Fp32));        // dot_f
        return cur;
    };
    for (uint32_t cand_tm : {128u, 64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
        const uint32_t tm = std::min(cfg.M, cand_tm);
        for (uint32_t cand_tk : {512u, 256u, 128u, 64u, 32u, 16u}) {
            const uint32_t tk = std::min(max_k, cand_tk);
            if (tk > 0 && calc_lmem(tm, tk) <= kLaneSize) {
                chosen_tm = tm;
                chosen_tk = tk;
                break;
            }
        }
        if (chosen_tm > 0) break;
    }
    if (chosen_tm == 0) {
        throw std::runtime_error("emit_weighted_indexer_score_4core: LMEM overflow");
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t q_stride = align64(lmem_bytes(chosen_tm, D, TiuPrec::Bf16));
    const uint32_t q_base = alloc(H * q_stride);
    const uint32_t w_bf = alloc(lmem_bytes(chosen_tm, 1u, TiuPrec::Bf16));
    const uint32_t w_stride = align64(lmem_bytes(chosen_tm, 1u, TiuPrec::Fp32));
    const uint32_t w_base = alloc(H * w_stride);
    const uint32_t k_sz = lmem_bytes(chosen_tk, D, TiuPrec::Bf16);
    const uint32_t k_bf[2] = {alloc(k_sz), alloc(k_sz)};
    const uint32_t mk_sz = lmem_bytes(chosen_tm, chosen_tk, TiuPrec::Fp32);
    const uint32_t mask_f[2] = {alloc(mk_sz), alloc(mk_sz)};
    const uint32_t acc_f[2] = {alloc(mk_sz), alloc(mk_sz)};
    const uint32_t dot_f = alloc(mk_sz);
    const uint32_t peak = cur;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t my_k = k_len[c];
        if (my_k == 0) continue;
        auto& st = cmd_buf.core(c);

        const uint32_t n_ktiles = div_up(my_k, chosen_tk);
        for (uint32_t m0 = 0; m0 < cfg.M; m0 += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, cfg.M - m0);
            // Hoist all H heads of Q and scaled W once per m0 tile!
            for (uint32_t h = 0; h < H; ++h) {
                const uint32_t q_h = q_base + h * q_stride;
                const uint32_t w_h = w_base + h * w_stride;
                const uint64_t qoff = cfg.offset_q_idx +
                                      (static_cast<uint64_t>(m0) * H * D + h * D) * 2ULL;
                const uint64_t woff = cfg.offset_w_idx +
                                      (static_cast<uint64_t>(m0) * H + h) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, D, H * D, DmaFormat::Bf16,
                                               cfg.tag_q_idx, qoff, q_h));
                st.emit_dma_tensor(make_s2l_2d(tm, 1u, H, DmaFormat::Bf16,
                                               cfg.tag_w_idx, woff, w_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, 1u, w_h, w_bf);
                if (cfg.w_scale != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, w_h, w_h,
                                  f32_bits(cfg.w_scale));
                }
            }

            auto load_k_and_mask = [&](uint32_t ti) {
                const uint32_t k0 = ti * chosen_tk;
                const uint32_t tk = std::min(chosen_tk, my_k - k0);
                const uint32_t kb = ti & 1u;
                const uint64_t koff = cfg.offset_k_cache +
                                      static_cast<uint64_t>(k_start[c] + k0) * D * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tk, D, D, DmaFormat::Bf16,
                                               cfg.tag_k_cache, koff, k_bf[kb]));
                const uint64_t moff = cfg.offset_mask +
                                      (static_cast<uint64_t>(m0) * cfg.n_kv + k_start[c] + k0) * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, tk, cfg.n_kv, DmaFormat::Fp32,
                                               cfg.tag_mask, moff, mask_f[kb]));
            };
            auto store_scores = [&](uint32_t ti) {
                const uint32_t k0 = ti * chosen_tk;
                const uint32_t tk = std::min(chosen_tk, my_k - k0);
                const uint64_t soff = cfg.offset_scores +
                                      (static_cast<uint64_t>(m0) * cfg.n_kv + k_start[c] + k0) * 4ULL;
                st.emit_dma_tensor(make_l2s_2d(tm, tk, cfg.n_kv, DmaFormat::Fp32,
                                               acc_f[ti & 1u], cfg.tag_scores, soff));
            };

            load_k_and_mask(0u);
            for (uint32_t ti = 0; ti < n_ktiles; ++ti) {
                const uint32_t k0 = ti * chosen_tk;
                const uint32_t tk = std::min(chosen_tk, my_k - k0);
                const uint32_t kb = ti & 1u;

                st.parallel_begin();
                if (ti > 0u) store_scores(ti - 1u);
                if (ti + 1u < n_ktiles) load_k_and_mask(ti + 1u);

                // Accumulate sum_{h=0..H-1} relu(q[m, h, :] . k[ik, :]) * (w[m, h] * w_scale)
                for (uint32_t h = 0; h < H; ++h) {
                    const uint32_t q_h = q_base + h * q_stride;
                    const uint32_t w_h = w_base + h * w_stride;
                    st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tk, tk, D, q_h, k_bf[kb], dot_f, TiuPrec::Fp32));
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tk, dot_f, dot_f, f32_bits(0.0f));
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, tk, dot_f, dot_f, w_h);
                    if (h == 0u) {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tk, acc_f[kb], dot_f, mask_f[kb]);
                    } else {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tk, acc_f[kb], acc_f[kb], dot_f);
                    }
                }
                st.parallel_end();
            }
            store_scores(n_ktiles - 1u);
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak;
}

uint32_t emit_indexer_bottomk_mask_4core(MultiCoreCmdBuffer& cmd_buf,
                                         const IndexerBottomKMaskConfig& cfg) {
    if (cfg.kv_bucket == 0 || (cfg.kv_bucket % kNpuNum) != 0 ||
        cfg.top_k == 0 || cfg.top_k >= cfg.kv_bucket) {
        throw std::invalid_argument("IndexerBottomKMaskConfig: invalid kv_bucket/top_k");
    }
    const uint32_t B = cfg.kv_bucket;
    const uint32_t w = B / kNpuNum;
    const uint32_t n_drop = B - cfg.top_k;

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t sc_f = alloc(lmem_bytes(kNpuNum, w, TiuPrec::Fp32));
    const uint32_t mk_f = alloc(lmem_bytes(kNpuNum, w, TiuPrec::Fp32));
    const uint32_t iota_i = alloc(lmem_bytes(kNpuNum, w, TiuPrec::Int32));
    const uint32_t cand_i = alloc(lmem_bytes(kNpuNum, w, TiuPrec::Int32));
    const uint32_t red16_f = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
    const uint32_t red1_f = alloc(lmem_bytes(1u, kNpuNum, TiuPrec::Fp32));
    const uint32_t red16_i = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Int32));
    const uint32_t red1_i = alloc(lmem_bytes(1u, kNpuNum, TiuPrec::Int32));
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_indexer_bottomk_mask_4core: LMEM overflow");
    }

    auto& st = cmd_buf.core(0);
    st.emit_dma_tensor(make_s2l_2d(kNpuNum, w, w, DmaFormat::Fp32, cfg.tag_scores, cfg.offset_scores, sc_f));
    st.emit_dma_tensor(make_s2l_2d(kNpuNum, w, w, DmaFormat::Fp32, cfg.tag_base_mask, cfg.offset_base_mask, mk_f));
    st.emit_dma_tensor(make_s2l_2d(kNpuNum, w, w, DmaFormat::Int32, cfg.tag_aux, cfg.offset_iota_u32, iota_i));

    const uint32_t big_pos_bits = f32_bits(1e30f);
    const uint32_t neg_mask_bits = f32_bits(-1e9f);

    for (uint32_t it = 0; it < n_drop; ++it) {
        emit_reduce_w(st, ReduceEuType::Min, TiuPrec::Fp32, kNpuNum, w, red16_f, sc_f);
        emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, kNpuNum, red1_f, red16_f);
        emit_reduce_w(st, ReduceEuType::Min, TiuPrec::Fp32, 1u, kNpuNum, red1_f, red1_f);
        emit_lane_bcast(st, TiuPrec::Fp32, 1u, red16_f, red1_f);

        {
            CmpDesc eq;
            eq.tsk_eu_typ = CmpEuType::Se;
            eq.opt_opd0_prec = TiuPrec::Fp32;
            eq.opt_opd2_prec = TiuPrec::Int32;
            eq.short_opd1_str = ShortStride::UserStride;
            eq.opd1_c_str = kEuBytes / 4u;
            eq.res0_c = static_cast<uint16_t>(kNpuNum);
            eq.res0_w = static_cast<uint16_t>(w);
            eq.opd0_addr = sc_f;
            eq.opd1_addr = red16_f;
            eq.opd2_addr = iota_i;
            eq.opt_opd3_const = 1;
            eq.opd3_addr = 0u;
            eq.res0_addr = cand_i;
            st.emit_cmp(eq);
        }
        emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Int32, kNpuNum, w, red16_i, cand_i);
        emit_wc_ts_2d(st, TiuPrec::Int32, 1u, kNpuNum, red1_i, red16_i);
        emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Int32, 1u, kNpuNum, red1_i, red1_i);
        emit_lane_bcast(st, TiuPrec::Int32, 1u, red16_i, red1_i);

        {
            CmpDesc mask_upd;
            mask_upd.tsk_eu_typ = CmpEuType::Se;
            mask_upd.opt_opd0_prec = TiuPrec::Int32;
            mask_upd.opt_opd2_prec = TiuPrec::Fp32;
            mask_upd.short_opd1_str = ShortStride::UserStride;
            mask_upd.opd1_c_str = kEuBytes / 4u;
            mask_upd.res0_c = static_cast<uint16_t>(kNpuNum);
            mask_upd.res0_w = static_cast<uint16_t>(w);
            mask_upd.opd0_addr = iota_i;
            mask_upd.opd1_addr = red16_i;
            mask_upd.opt_opd2_const = 1;
            mask_upd.opd2_addr = neg_mask_bits;
            mask_upd.opt_opd3_const = 0;
            mask_upd.opd3_addr = mk_f;
            mask_upd.res0_addr = mk_f;
            st.emit_cmp(mask_upd);

            if (it + 1u < n_drop) {
                mask_upd.opd2_addr = big_pos_bits;
                mask_upd.opd3_addr = sc_f;
                mask_upd.res0_addr = sc_f;
                st.emit_cmp(mask_upd);
            }
        }
    }

    st.emit_dma_tensor(make_l2s_2d(kNpuNum, w, w, DmaFormat::Fp32, mk_f, cfg.tag_out_mask, cfg.offset_out_mask));
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

uint32_t emit_indexer_topk_mask_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                              const IndexerTopKMaskPrefillConfig& cfg) {
    if (cfg.M == 0 || cfg.kv_bucket == 0 || cfg.top_k == 0 || cfg.top_k >= cfg.kv_bucket) {
        throw std::invalid_argument("IndexerTopKMaskPrefillConfig: invalid M/kv_bucket/top_k");
    }
    const uint32_t W = cfg.kv_bucket;
    const uint32_t nc = cmd_buf.num_cores();

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t iota_i = alloc(lmem_bytes(kNpuNum, W, TiuPrec::Int32));
    const uint32_t sc_f = alloc(lmem_bytes(kNpuNum, W, TiuPrec::Fp32));
    const uint32_t mk_f = alloc(lmem_bytes(kNpuNum, W, TiuPrec::Fp32));
    const uint32_t key_i = alloc(lmem_bytes(kNpuNum, W, TiuPrec::Int32));
    const uint32_t tmp_f = alloc(lmem_bytes(kNpuNum, W, TiuPrec::Fp32));

    const uint32_t ans_i = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Int32));
    const uint32_t cand_i = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Int32));
    const uint32_t cand_m1_i = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Int32));
    const uint32_t cnt_f = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
    const uint32_t rem_f = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
    const uint32_t c_ans_i = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Int32));
    const uint32_t c_cand_i = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Int32));
    const uint32_t c_cand_p1_i = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Int32));
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_indexer_topk_mask_prefill_4core: LMEM overflow");
    }

    uint32_t max_col_bit = 0;
    while ((1u << (max_col_bit + 1u)) <= W) ++max_col_bit;

    const uint32_t topk_half_bits = f32_bits(static_cast<float>(cfg.top_k) - 0.5f);
    const uint32_t topk_plus_half_bits = f32_bits(static_cast<float>(cfg.top_k) + 0.5f);
    const uint32_t one_bits = f32_bits(1.0f);
    const uint32_t half_bits = f32_bits(0.5f);
    const uint32_t neg_one_bits = f32_bits(-1.0f);
    const uint32_t mask_thresh_bits = f32_bits(-5e8f);
    const uint32_t neg_mask_bits = f32_bits(-1e9f);

    for (uint32_t c = 0; c < nc; ++c) {
        const uint32_t m_beg = (cfg.M * c) / nc;
        const uint32_t m_end = (cfg.M * (c + 1u)) / nc;
        if (m_beg >= m_end) continue;
        auto& st = cmd_buf.core(c);

        // Load [1, W] 1-based iota (1..W) once per core and broadcast to all 16 lanes (dst != src)
        st.emit_dma_tensor(make_s2l_2d(1u, W, W, DmaFormat::Int32,
                                       cfg.tag_aux, cfg.offset_iota_1based, tmp_f));
        emit_lane_bcast(st, TiuPrec::Int32, W, iota_i, tmp_f);

        for (uint32_t m = m_beg; m < m_end; m += kNpuNum) {
            const uint32_t tm = std::min(kNpuNum, m_end - m);
            const uint64_t row_off = static_cast<uint64_t>(m) * W * sizeof(float);
            st.emit_dma_tensor(make_s2l_2d(tm, W, W, DmaFormat::Fp32,
                                           cfg.tag_scores, cfg.offset_scores + row_off, sc_f));
            st.emit_dma_tensor(make_s2l_2d(tm, W, W, DmaFormat::Fp32,
                                           cfg.tag_base_mask, cfg.offset_base_mask + row_off, mk_f));

            // 1. NaN-poison guard + -0.0f canonicalization -> order-preserving signed int32 key_i
            {
                CmpDesc gd;
                gd.tsk_eu_typ = CmpEuType::Sg;
                gd.opt_opd0_prec = TiuPrec::Fp32;
                gd.opt_opd2_prec = TiuPrec::Fp32;
                gd.opt_opd1_const = 1;
                gd.opt_opd3_const = 1;
                gd.res0_c = static_cast<uint16_t>(tm);
                gd.res0_w = static_cast<uint16_t>(W);
                gd.opd0_addr = mk_f;
                gd.opd1_addr = mask_thresh_bits;
                gd.opd2_addr = sc_f;
                gd.opd3_addr = neg_mask_bits;
                gd.res0_addr = sc_f;
                st.emit_cmp(gd);
            }
            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, W, sc_f, sc_f, 0u); // -0.0f -> +0.0f
            emit_ar_const(st, ArEuType::Xor, TiuPrec::Int32, tm, W, key_i, sc_f, 0x7FFFFFFFu);
            {
                CmpDesc flip;
                flip.tsk_eu_typ = CmpEuType::Sl;
                flip.opt_opd0_prec = TiuPrec::Int32;
                flip.opt_opd2_prec = TiuPrec::Int32;
                flip.opt_opd1_const = 1;
                flip.res0_c = static_cast<uint16_t>(tm);
                flip.res0_w = static_cast<uint16_t>(W);
                flip.opd0_addr = sc_f;
                flip.opd1_addr = 0u;
                flip.opd2_addr = key_i;
                flip.opd3_addr = sc_f;
                flip.res0_addr = key_i;
                st.emit_cmp(flip);
            }

            // 2. Exact 32-bit signed binary search for ans_i = max key with #{j : key_i[j] >= ans_i} >= top_k
            // Bit 31 (sign): test key_i >= 0  <=>  key_i > -1
            {
                CmpDesc c31;
                c31.tsk_eu_typ = CmpEuType::Sg;
                c31.opt_opd0_prec = TiuPrec::Int32;
                c31.opt_opd2_prec = TiuPrec::Fp32;
                c31.opt_opd1_const = 1;
                c31.opt_opd2_const = 1;
                c31.opt_opd3_const = 1;
                c31.res0_c = static_cast<uint16_t>(tm);
                c31.res0_w = static_cast<uint16_t>(W);
                c31.opd0_addr = key_i;
                c31.opd1_addr = 0xFFFFFFFFu; // -1
                c31.opd2_addr = one_bits;
                c31.opd3_addr = 0u;
                c31.res0_addr = tmp_f;
                st.emit_cmp(c31);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, W, cnt_f, tmp_f);

                CmpDesc u31;
                u31.tsk_eu_typ = CmpEuType::Sg;
                u31.opt_opd0_prec = TiuPrec::Fp32;
                u31.opt_opd2_prec = TiuPrec::Int32;
                u31.opt_opd1_const = 1;
                u31.opt_opd2_const = 1;
                u31.opt_opd3_const = 1;
                u31.res0_c = static_cast<uint16_t>(tm);
                u31.res0_w = 1;
                u31.opd0_addr = cnt_f;
                u31.opd1_addr = topk_half_bits;
                u31.opd2_addr = 0u;
                u31.opd3_addr = 0x80000000u; // INT32_MIN
                u31.res0_addr = ans_i;
                st.emit_cmp(u31);
            }

            // Bits 30..0: cand = ans + (1 << b), test key_i > (cand - 1)
            for (int bit = 30; bit >= 0; --bit) {
                emit_ar_const(st, ArEuType::Add, TiuPrec::Int32, tm, 1u, cand_i, ans_i, 1u << bit);
                emit_ar_const(st, ArEuType::Add, TiuPrec::Int32, tm, 1u, cand_m1_i, cand_i, 0xFFFFFFFFu);

                CmpDesc ge;
                ge.tsk_eu_typ = CmpEuType::Sg;
                ge.opt_opd0_prec = TiuPrec::Int32;
                ge.opt_opd2_prec = TiuPrec::Fp32;
                ge.opt_opd2_const = 1;
                ge.opt_opd3_const = 1;
                ge.short_opd1_str = ShortStride::UserStride;
                ge.opd1_c_str = kEuBytes / 4u;
                ge.res0_c = static_cast<uint16_t>(tm);
                ge.res0_w = static_cast<uint16_t>(W);
                ge.opd0_addr = key_i;
                ge.opd1_addr = cand_m1_i;
                ge.opd2_addr = one_bits;
                ge.opd3_addr = 0u;
                ge.res0_addr = tmp_f;
                st.emit_cmp(ge);

                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, W, cnt_f, tmp_f);

                CmpDesc upd;
                upd.tsk_eu_typ = CmpEuType::Sg;
                upd.opt_opd0_prec = TiuPrec::Fp32;
                upd.opt_opd2_prec = TiuPrec::Int32;
                upd.opt_opd1_const = 1;
                upd.res0_c = static_cast<uint16_t>(tm);
                upd.res0_w = 1;
                upd.opd0_addr = cnt_f;
                upd.opd1_addr = topk_half_bits;
                upd.opd2_addr = cand_i;
                upd.opd3_addr = ans_i;
                upd.res0_addr = ans_i;
                st.emit_cmp(upd);
            }

            // 3. Exact smallest-index tie-break among key_i == ans_i
            // cnt_gt = #{j : key_i[j] > ans_i}; rem_f = (top_k + 0.5f) - cnt_gt
            {
                CmpDesc gt;
                gt.tsk_eu_typ = CmpEuType::Sg;
                gt.opt_opd0_prec = TiuPrec::Int32;
                gt.opt_opd2_prec = TiuPrec::Fp32;
                gt.opt_opd2_const = 1;
                gt.opt_opd3_const = 1;
                gt.short_opd1_str = ShortStride::UserStride;
                gt.opd1_c_str = kEuBytes / 4u;
                gt.res0_c = static_cast<uint16_t>(tm);
                gt.res0_w = static_cast<uint16_t>(W);
                gt.opd0_addr = key_i;
                gt.opd1_addr = ans_i;
                gt.opd2_addr = one_bits;
                gt.opd3_addr = 0u;
                gt.res0_addr = tmp_f;
                st.emit_cmp(gt);

                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, W, cnt_f, tmp_f);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, cnt_f, cnt_f, neg_one_bits);
                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, rem_f, cnt_f, topk_plus_half_bits);

                // Reuse dead sc_f to hold is_eq_f = (key_i == ans_i) ? 1.0f : 0.0f
                CmpDesc eq;
                eq.tsk_eu_typ = CmpEuType::Se;
                eq.opt_opd0_prec = TiuPrec::Int32;
                eq.opt_opd2_prec = TiuPrec::Fp32;
                eq.opt_opd2_const = 1;
                eq.opt_opd3_const = 1;
                eq.short_opd1_str = ShortStride::UserStride;
                eq.opd1_c_str = kEuBytes / 4u;
                eq.res0_c = static_cast<uint16_t>(tm);
                eq.res0_w = static_cast<uint16_t>(W);
                eq.opd0_addr = key_i;
                eq.opd1_addr = ans_i;
                eq.opd2_addr = one_bits;
                eq.opd3_addr = 0u;
                eq.res0_addr = sc_f;
                st.emit_cmp(eq);

                // c_ans_i = 0
                ArDesc z;
                z.tsk_eu_typ = ArEuType::Copy;
                z.tsk_opd_num = 1;
                z.opt_opd0_const = 1;
                z.opt_res0_prec = TiuPrec::Int32;
                z.opt_opd0_prec = TiuPrec::Int32;
                z.res0_c = static_cast<uint16_t>(tm);
                z.res0_w = 1;
                z.res0_addr = c_ans_i;
                z.opd0_addr = 0u;
                st.emit_ar(z);
            }

            // Binary search c_ans_i in [0, W]: largest c_ans with #{iota_1based <= c_ans && is_eq} <= rem
            for (int bit = static_cast<int>(max_col_bit); bit >= 0; --bit) {
                emit_ar_const(st, ArEuType::Add, TiuPrec::Int32, tm, 1u, c_cand_i, c_ans_i, 1u << bit);
                emit_ar_const(st, ArEuType::Add, TiuPrec::Int32, tm, 1u, c_cand_p1_i, c_cand_i, 1u);

                CmpDesc tie_lt;
                tie_lt.tsk_eu_typ = CmpEuType::Sl;
                tie_lt.opt_opd0_prec = TiuPrec::Int32;
                tie_lt.opt_opd2_prec = TiuPrec::Fp32;
                tie_lt.opt_opd3_const = 1;
                tie_lt.short_opd1_str = ShortStride::UserStride;
                tie_lt.opd1_c_str = kEuBytes / 4u;
                tie_lt.res0_c = static_cast<uint16_t>(tm);
                tie_lt.res0_w = static_cast<uint16_t>(W);
                tie_lt.opd0_addr = iota_i;
                tie_lt.opd1_addr = c_cand_p1_i;
                tie_lt.opd2_addr = sc_f;
                tie_lt.opd3_addr = 0u;
                tie_lt.res0_addr = tmp_f;
                st.emit_cmp(tie_lt);

                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tm, W, cnt_f, tmp_f);

                CmpDesc upd_c;
                upd_c.tsk_eu_typ = CmpEuType::Sl;
                upd_c.opt_opd0_prec = TiuPrec::Fp32;
                upd_c.opt_opd2_prec = TiuPrec::Int32;
                upd_c.res0_c = static_cast<uint16_t>(tm);
                upd_c.res0_w = 1;
                upd_c.opd0_addr = cnt_f;
                upd_c.opd1_addr = rem_f;
                upd_c.opd2_addr = c_cand_i;
                upd_c.opd3_addr = c_ans_i;
                upd_c.res0_addr = c_ans_i;
                st.emit_cmp(upd_c);
            }

            // 4. Final mask: keep = (key_i > ans_i) || (is_eq && iota_1based <= c_ans_i)
            emit_ar_const(st, ArEuType::Add, TiuPrec::Int32, tm, 1u, c_cand_p1_i, c_ans_i, 1u);
            {
                CmpDesc kt;
                kt.tsk_eu_typ = CmpEuType::Sl;
                kt.opt_opd0_prec = TiuPrec::Int32;
                kt.opt_opd2_prec = TiuPrec::Fp32;
                kt.opt_opd3_const = 1;
                kt.short_opd1_str = ShortStride::UserStride;
                kt.opd1_c_str = kEuBytes / 4u;
                kt.res0_c = static_cast<uint16_t>(tm);
                kt.res0_w = static_cast<uint16_t>(W);
                kt.opd0_addr = iota_i;
                kt.opd1_addr = c_cand_p1_i;
                kt.opd2_addr = sc_f;
                kt.opd3_addr = 0u;
                kt.res0_addr = tmp_f;
                st.emit_cmp(kt);

                CmpDesc kg;
                kg.tsk_eu_typ = CmpEuType::Sg;
                kg.opt_opd0_prec = TiuPrec::Int32;
                kg.opt_opd2_prec = TiuPrec::Fp32;
                kg.opt_opd2_const = 1;
                kg.short_opd1_str = ShortStride::UserStride;
                kg.opd1_c_str = kEuBytes / 4u;
                kg.res0_c = static_cast<uint16_t>(tm);
                kg.res0_w = static_cast<uint16_t>(W);
                kg.opd0_addr = key_i;
                kg.opd1_addr = ans_i;
                kg.opd2_addr = one_bits;
                kg.opd3_addr = tmp_f;
                kg.res0_addr = tmp_f;
                st.emit_cmp(kg);

                CmpDesc fm;
                fm.tsk_eu_typ = CmpEuType::Sg;
                fm.opt_opd0_prec = TiuPrec::Fp32;
                fm.opt_opd2_prec = TiuPrec::Fp32;
                fm.opt_opd1_const = 1;
                fm.opt_opd3_const = 1;
                fm.res0_c = static_cast<uint16_t>(tm);
                fm.res0_w = static_cast<uint16_t>(W);
                fm.opd0_addr = tmp_f;
                fm.opd1_addr = half_bits;
                fm.opd2_addr = mk_f;
                fm.opd3_addr = neg_mask_bits;
                fm.res0_addr = mk_f;
                st.emit_cmp(fm);
            }

            st.emit_dma_tensor(make_l2s_2d(tm, W, W, DmaFormat::Fp32,
                                           mk_f, cfg.tag_out_mask, cfg.offset_out_mask + row_off));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// 4. Gated DeltaProduct Core Emitter (Multi-Step Householder Recurrent Attn)
// ============================================================================

uint32_t emit_gdp_core_4core(MultiCoreCmdBuffer& cmd_buf, const GdpCoreConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.n_seqs == 0 || (cfg.M % cfg.n_seqs) != 0 ||
        cfg.num_heads == 0 || (cfg.num_heads % num_cores) != 0 ||
        cfg.head_k_dim == 0 || (cfg.head_k_dim % 16u) != 0 ||
        cfg.head_v_dim == 0 || (cfg.head_v_dim % 16u) != 0 ||
        cfg.head_v_dim > cfg.head_k_dim || cfg.r_steps == 0 || cfg.conv_kernel != 4u) {
        throw std::invalid_argument("GdpCoreConfig: invalid dimensions");
    }

    const uint32_t n_seq_tokens = cfg.M / cfg.n_seqs;
    const uint32_t H = cfg.num_heads;
    const uint32_t D = cfg.head_k_dim;
    const uint32_t V = cfg.head_v_dim;
    const uint32_t R = cfg.r_steps;
    const uint32_t h_per_core = H / num_cores;
    const uint32_t q_dim = H * D;
    const uint32_t k_dim = R * H * D;
    const uint32_t v_dim = R * H * V;
    const uint32_t channels = q_dim + k_dim + v_dim;

    // Multi-sequence prefill: run each sequence independently with per-slot isolation
    if (cfg.n_seqs > 1u && n_seq_tokens > 1u) {
        uint32_t max_peak = 0;
        for (uint32_t s = 0; s < cfg.n_seqs; ++s) {
            GdpCoreConfig sub = cfg;
            sub.M = n_seq_tokens;
            sub.n_seqs = 1u;
            sub.offset_q_in = cfg.offset_q_in + static_cast<uint64_t>(s) * n_seq_tokens * q_dim * 2ULL;
            sub.offset_k_in = cfg.offset_k_in + static_cast<uint64_t>(s) * n_seq_tokens * k_dim * 2ULL;
            sub.offset_v_in = cfg.offset_v_in + static_cast<uint64_t>(s) * n_seq_tokens * v_dim * 2ULL;
            sub.offset_g_out = cfg.offset_g_out + static_cast<uint64_t>(s) * n_seq_tokens * H * V * 2ULL;
            sub.offset_alpha = cfg.offset_alpha + static_cast<uint64_t>(s) * n_seq_tokens * H * 2ULL;
            sub.offset_beta = cfg.offset_beta + static_cast<uint64_t>(s) * n_seq_tokens * R * H * 2ULL;
            sub.offset_out = cfg.offset_out + static_cast<uint64_t>(s) * n_seq_tokens * H * V * 2ULL;
            sub.offset_conv_state = cfg.offset_conv_state + static_cast<uint64_t>(s) * cfg.conv_state_slot_stride;
            sub.offset_rec_state = cfg.offset_rec_state + static_cast<uint64_t>(s) * cfg.rec_state_slot_stride;
            sub.emit_end_barrier = (s + 1u == cfg.n_seqs) ? cfg.emit_end_barrier : false;
            max_peak = std::max(max_peak, emit_gdp_core_4core(cmd_buf, sub));
        }
        return max_peak;
    }

    const bool is_decode = (n_seq_tokens == 1u);
    const bool use_wy = (!is_decode) && cfg.use_chunkwise_wy && (n_seq_tokens > 8u);
    const uint64_t rec_head_stride = cfg.rec_head_stride_bytes
                                         ? cfg.rec_head_stride_bytes
                                         : (static_cast<uint64_t>(D) * D * 4ULL);
    const uint8_t tag_q_in = cfg.tag_q_in ? cfg.tag_q_in : cfg.tag_act;
    const uint8_t tag_k_in = cfg.tag_k_in ? cfg.tag_k_in : cfg.tag_act;
    const uint8_t tag_v_in = cfg.tag_v_in ? cfg.tag_v_in : cfg.tag_act;
    const uint8_t tag_g_out = cfg.tag_g_out ? cfg.tag_g_out : cfg.tag_act;
    const uint8_t tag_alpha = cfg.tag_alpha ? cfg.tag_alpha : cfg.tag_act;
    const uint8_t tag_beta = cfg.tag_beta ? cfg.tag_beta : cfg.tag_act;
    const uint8_t tag_out = cfg.tag_out ? cfg.tag_out : cfg.tag_act;
    const uint8_t tag_wy_const = cfg.tag_wy_const ? cfg.tag_wy_const : cfg.tag_act;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    uint32_t peak_lmem = 0;

    // ------------------------------------------------------------------------
    // Fast Path: Single-Pass 16-Lane LMEM-Resident Fused GDP Decode (M == 1, n_seqs == 1)
    // Eliminates ALL intermediate DDR traffic (q_act, k_act, v_act, g_buf, beta_buf, o_buf),
    // merges Conv1d tap DMAs into 4D vectorized transfers, and 3-slot pipelines S_T + g_out + out!
    // ------------------------------------------------------------------------
    if (is_decode && cfg.M == 1u && cfg.n_seqs == 1u && cfg.use_fused_decode_m1 &&
        (D % kNpuNum) == 0 && (V % kNpuNum) == 0 &&
        (D / kNpuNum) <= kNpuNum && (V / kNpuNum) <= kNpuNum &&
        h_per_core > 0u && h_per_core <= 16u && R <= 8u) {
        const uint32_t d16 = D / kNpuNum;
        const uint32_t v16 = V / kNpuNum;
        const uint32_t tap_w = h_per_core * kNpuNum;
        const uint32_t tap_f_sz = align64(lmem_bytes(kNpuNum, tap_w, TiuPrec::Fp32));
        const uint32_t tap_bf_sz = align64(lmem_bytes(kNpuNum, tap_w, TiuPrec::Bf16));
        const uint32_t head_v16_f_sz = align64(lmem_bytes(kNpuNum, v16, TiuPrec::Fp32));
        const uint32_t head_d16_f_sz = align64(lmem_bytes(kNpuNum, d16, TiuPrec::Fp32));
        const uint32_t qk_seg_f_sz = align64(lmem_bytes(1u, h_per_core * D, TiuPrec::Fp32));
        const uint32_t v_seg_f_sz = h_per_core * head_v16_f_sz;

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t q_out_lmem = alloc(qk_seg_f_sz);
        std::vector<uint32_t> k_out_lmem(R), v_out_lmem(R);
        for (uint32_t stp = 0; stp < R; ++stp) k_out_lmem[stp] = alloc(qk_seg_f_sz);
        for (uint32_t stp = 0; stp < R; ++stp) v_out_lmem[stp] = alloc(v_seg_f_sz);
        const uint32_t eg_sc_base = alloc(h_per_core * 64u);
        const uint32_t bt_sc_base = alloc(R * h_per_core * 64u);
        const uint32_t work_base = cur;

        // Phase A scratch (Conv1d + SiLU + L2-Norm + Gates)
        uint32_t a_cur = work_base;
        auto alloc_a = [&](uint32_t sz) { uint32_t a = a_cur; a_cur += align64(sz); return a; };
        uint32_t r_buf[3], x_bf[3], w_buf[2];
        for (int b = 0; b < 3; ++b) {
            r_buf[b] = alloc_a(4u * tap_f_sz);
            x_bf[b] = alloc_a(tap_bf_sz);
        }
        for (int b = 0; b < 2; ++b) w_buf[b] = alloc_a(4u * tap_f_sz);
        const uint32_t acc_a = alloc_a(tap_f_sz);
        const uint32_t prod = alloc_a(tap_f_sz);
        const uint32_t t0 = alloc_a(tap_f_sz), t1 = alloc_a(tap_f_sz),
                       t2 = alloc_a(tap_f_sz), t3 = alloc_a(tap_f_sz), t4 = alloc_a(tap_f_sz);
        const uint32_t head_16_tmp = alloc_a(std::max(head_d16_f_sz, head_v16_f_sz));
        const uint32_t qk_col_tmp = alloc_a(lmem_bytes(D, 1u, TiuPrec::Fp32));
        const uint32_t red16_a = alloc_a(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        const uint32_t red1_a = alloc_a(lmem_bytes(1u, kNpuNum, TiuPrec::Fp32));
        const uint32_t g_in_bf = alloc_a(lmem_bytes(1u, h_per_core, TiuPrec::Bf16));
        const uint32_t g_xf = alloc_a(lmem_bytes(1u, h_per_core, TiuPrec::Fp32));
        const uint32_t g_outf = alloc_a(lmem_bytes(1u, h_per_core, TiuPrec::Fp32));
        const uint32_t g_na = alloc_a(lmem_bytes(1u, h_per_core, TiuPrec::Fp32));
        const uint32_t g_dt = alloc_a(lmem_bytes(1u, h_per_core, TiuPrec::Fp32));

        // Phase B scratch (3-slot pipelined R-step Householder + 16-lane Gate-Before-RMSNorm)
        uint32_t b_cur = work_base;
        auto alloc_b = [&](uint32_t sz) { uint32_t a = b_cur; b_cur += align64(sz); return a; };
        const uint32_t vd_f_sz = lmem_bytes(V, D, TiuPrec::Fp32);
        const uint32_t v_col_sz = lmem_bytes(V, 1u, TiuPrec::Fp32);
        const uint32_t rowbc_sz = lmem_bytes(kNpuNum, D, TiuPrec::Fp32);
        const uint32_t scbc_sz = lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32);
        const uint32_t v16x16_bf_sz = lmem_bytes(v16, kNpuNum, TiuPrec::Bf16);
        const uint32_t v16x16_f_sz = lmem_bytes(v16, kNpuNum, TiuPrec::Fp32);
        const uint32_t h16xv16_f_sz = lmem_bytes(kNpuNum, v16, TiuPrec::Fp32);
        const uint32_t h16xv16_bf_sz = lmem_bytes(kNpuNum, v16, TiuPrec::Bf16);

        uint32_t s_ring[3], g_ring[3], nw_ring[3], out_ring[3];
        for (int b = 0; b < 3; ++b) {
            s_ring[b] = alloc_b(vd_f_sz);
            g_ring[b] = alloc_b(v16x16_bf_sz);
            nw_ring[b] = alloc_b(v16x16_f_sz);
            out_ring[b] = alloc_b(v16x16_bf_sz);
        }
        const uint32_t ds_mat = alloc_b(vd_f_sz);
        const uint32_t kv_bc = alloc_b(rowbc_sz);
        const uint32_t v_col = alloc_b(v_col_sz);
        const uint32_t mem_col = alloc_b(v_col_sz);
        const uint32_t d_col = alloc_b(v_col_sz);
        const uint32_t sc_bc = alloc_b(scbc_sz);
        const uint32_t o_16 = alloc_b(h16xv16_f_sz);
        const uint32_t nw_16 = alloc_b(h16xv16_f_sz);
        const uint32_t g_16_bf = alloc_b(h16xv16_bf_sz);
        const uint32_t out_16_bf = alloc_b(h16xv16_bf_sz);
        const uint32_t g_f = alloc_b(h16xv16_f_sz);
        const uint32_t sig_f = alloc_b(h16xv16_f_sz);
        const uint32_t st0 = alloc_b(h16xv16_f_sz), st1 = alloc_b(h16xv16_f_sz),
                       st2 = alloc_b(h16xv16_f_sz), st3 = alloc_b(h16xv16_f_sz);
        const uint32_t s5_red16 = alloc_b(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        const uint32_t s5_red1 = alloc_b(lmem_bytes(1u, kNpuNum, TiuPrec::Fp32));

        const uint32_t needed_lmem = std::max(a_cur, b_cur);
        if (needed_lmem <= kLaneSize) {
            const uint32_t tap_f_elems = tap_f_sz / 4u;
            const uint32_t tap_bf_elems = tap_bf_sz / 2u;
            const float inv_v = 1.0f / static_cast<float>(V);

            auto make_s2l_taps = [&](uint32_t n_taps, uint32_t c_lanes, uint32_t head_dim,
                                     DmaFormat fmt, uint8_t src_tag, uint64_t src_off,
                                     uint32_t dst_lmem) -> DmaTensorDesc {
                const uint32_t dst_n_elems = (fmt == DmaFormat::Fp32) ? tap_f_elems : tap_bf_elems;
                DmaTensorDesc d;
                d.src_data_format = fmt;
                d.stride_enable = 1;
                d.src_nsize = static_cast<uint16_t>(n_taps);
                d.src_csize = static_cast<uint16_t>(c_lanes);
                d.src_hsize = static_cast<uint16_t>(h_per_core);
                d.src_wsize = static_cast<uint16_t>(kNpuNum);
                d.src_nstride = channels;
                d.src_cstride = kNpuNum;
                d.src_hstride = head_dim;
                d.src_wstride = 1;
                d.dst_nsize = static_cast<uint16_t>(n_taps);
                d.dst_csize = static_cast<uint16_t>(c_lanes);
                d.dst_hsize = static_cast<uint16_t>(h_per_core);
                d.dst_wsize = static_cast<uint16_t>(kNpuNum);
                d.dst_nstride = dst_n_elems;
                d.dst_cstride = dst_n_elems;
                d.dst_hstride = kNpuNum;
                d.dst_wstride = 1;
                d.src_addr = make_tagged_addr(src_tag, src_off);
                d.dst_addr = make_lmem_dma_addr(dst_lmem);
                return d;
            };
            auto make_l2s_taps = [&](uint32_t n_taps, uint32_t c_lanes, uint32_t head_dim,
                                     uint32_t src_lmem, uint8_t dst_tag, uint64_t dst_off) -> DmaTensorDesc {
                DmaTensorDesc d;
                d.src_data_format = DmaFormat::Fp32;
                d.stride_enable = 1;
                d.src_nsize = static_cast<uint16_t>(n_taps);
                d.src_csize = static_cast<uint16_t>(c_lanes);
                d.src_hsize = static_cast<uint16_t>(h_per_core);
                d.src_wsize = static_cast<uint16_t>(kNpuNum);
                d.src_nstride = tap_f_elems;
                d.src_cstride = tap_f_elems;
                d.src_hstride = kNpuNum;
                d.src_wstride = 1;
                d.dst_nsize = static_cast<uint16_t>(n_taps);
                d.dst_csize = static_cast<uint16_t>(c_lanes);
                d.dst_hsize = static_cast<uint16_t>(h_per_core);
                d.dst_wsize = static_cast<uint16_t>(kNpuNum);
                d.dst_nstride = channels;
                d.dst_cstride = kNpuNum;
                d.dst_hstride = head_dim;
                d.dst_wstride = 1;
                d.src_addr = make_lmem_dma_addr(src_lmem);
                d.dst_addr = make_tagged_addr(dst_tag, dst_off);
                return d;
            };

            struct ConvSeg {
                uint32_t c_lanes;
                uint32_t head_dim;
                uint32_t ch_off;
                uint8_t in_tag;
                uint64_t in_off;
                uint32_t dst_lmem;
                bool is_v;
                bool is_q;
            };

            for (uint32_t c = 0; c < num_cores; ++c) {
                auto& st = cmd_buf.core(c);
                const uint32_t h0 = c * h_per_core;

                auto pack_col_to_16 = [&](uint32_t dst_16, uint32_t src_col, uint32_t n_sl) {
                    ArDesc a;
                    a.tsk_eu_typ = ArEuType::Copy;
                    a.tsk_opd_num = 1;
                    a.opt_res0_prec = TiuPrec::Fp32;
                    a.opt_opd0_prec = TiuPrec::Fp32;
                    a.short_res0_str = ShortStride::UserStride;
                    a.short_opd0_str = ShortStride::UserStride;
                    a.res0_n = 1; a.res0_c = static_cast<uint16_t>(kNpuNum);
                    a.res0_h = static_cast<uint16_t>(n_sl); a.res0_w = 1;
                    a.res0_addr = dst_16;
                    a.opd0_addr = src_col;
                    a.res0_h_str = 1; a.res0_w_str = 1;
                    a.opd0_h_str = 8; a.opd0_w_str = 1;
                    st.emit_ar(a);
                };
                auto unpack_16_to_col = [&](uint32_t dst_col, uint32_t src_16, uint32_t n_sl) {
                    ArDesc a;
                    a.tsk_eu_typ = ArEuType::Copy;
                    a.tsk_opd_num = 1;
                    a.opt_res0_prec = TiuPrec::Fp32;
                    a.opt_opd0_prec = TiuPrec::Fp32;
                    a.short_res0_str = ShortStride::UserStride;
                    a.short_opd0_str = ShortStride::UserStride;
                    a.res0_n = 1; a.res0_c = static_cast<uint16_t>(kNpuNum);
                    a.res0_h = static_cast<uint16_t>(n_sl); a.res0_w = 1;
                    a.res0_addr = dst_col;
                    a.opd0_addr = src_16;
                    a.res0_h_str = 8; a.res0_w_str = 1;
                    a.opd0_h_str = 1; a.opd0_w_str = 1;
                    st.emit_ar(a);
                };

                // Build segment list: Q, K[0..R-1], V[0..R-1]
                std::vector<ConvSeg> segs;
                segs.reserve(1u + 2u * R);
                segs.push_back({d16, D, h0 * D, tag_q_in, cfg.offset_q_in + static_cast<uint64_t>(h0 * D) * 2ULL,
                                q_out_lmem, false, true});
                for (uint32_t stp = 0; stp < R; ++stp) {
                    const uint32_t k_col = (stp * H + h0) * D;
                    segs.push_back({d16, D, q_dim + k_col, tag_k_in, cfg.offset_k_in + static_cast<uint64_t>(k_col) * 2ULL,
                                    k_out_lmem[stp], false, false});
                }
                for (uint32_t stp = 0; stp < R; ++stp) {
                    const uint32_t v_col_off = (stp * H + h0) * V;
                    segs.push_back({v16, V, q_dim + k_dim + v_col_off, tag_v_in,
                                    cfg.offset_v_in + static_cast<uint64_t>(v_col_off) * 2ULL,
                                    v_out_lmem[stp], true, false});
                }

                // Phase A1: 3-slot pipelined Conv1d + SiLU + 16-lane L2-Norm
                auto load_seg = [&](size_t si) {
                    const auto& sg = segs[si];
                    const uint32_t slot = static_cast<uint32_t>(si % 3u);
                    const uint32_t wb = static_cast<uint32_t>(si & 1u);
                    st.emit_dma_tensor(make_s2l_taps(
                        4u, sg.c_lanes, sg.head_dim, DmaFormat::Fp32, cfg.tag_conv_w,
                        cfg.offset_conv_w + static_cast<uint64_t>(sg.ch_off) * 4ULL, w_buf[wb]));
                    st.emit_dma_tensor(make_s2l_taps(
                        3u, sg.c_lanes, sg.head_dim, DmaFormat::Fp32, cfg.tag_conv_state,
                        cfg.offset_conv_state + (static_cast<uint64_t>(channels) + sg.ch_off) * 4ULL, r_buf[slot]));
                    st.emit_dma_tensor(make_s2l_taps(
                        1u, sg.c_lanes, sg.head_dim, DmaFormat::Bf16, sg.in_tag, sg.in_off, x_bf[slot]));
                };
                auto store_seg_state = [&](size_t si) {
                    const auto& sg = segs[si];
                    const uint32_t slot = static_cast<uint32_t>(si % 3u);
                    st.emit_dma_tensor(make_l2s_taps(
                        3u, sg.c_lanes, sg.head_dim, r_buf[slot] + tap_f_sz, cfg.tag_conv_state,
                        cfg.offset_conv_state + (static_cast<uint64_t>(channels) + sg.ch_off) * 4ULL));
                };
                auto compute_seg = [&](size_t si) {
                    const auto& sg = segs[si];
                    const uint32_t slot = static_cast<uint32_t>(si % 3u);
                    const uint32_t wb = static_cast<uint32_t>(si & 1u);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, sg.c_lanes, tap_w,
                                 r_buf[slot] + 3u * tap_f_sz, x_bf[slot]);
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint32_t rk = r_buf[slot] + k * tap_f_sz;
                        const uint32_t wk = w_buf[wb] + k * tap_f_sz;
                        if (k == 0u) {
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, sg.c_lanes, tap_w, acc_a, rk, wk);
                        } else {
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, sg.c_lanes, tap_w, prod, rk, wk);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, sg.c_lanes, tap_w, acc_a, acc_a, prod);
                        }
                    }
                    emit_lmem_fp32_sigmoid(st, sg.c_lanes, tap_w, acc_a, prod, t0, t1, t2, t3);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, sg.c_lanes, tap_w, acc_a, acc_a, prod);

                    for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                        const uint32_t h_c16 = acc_a + hl * kNpuNum * 4u;
                        if (!sg.is_v) {
                            emit_wc_ts_2d(st, TiuPrec::Fp32, kNpuNum, d16, head_16_tmp, h_c16);
                            emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, kNpuNum, d16, red16_a, head_16_tmp);
                            emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, kNpuNum, red1_a, red16_a);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, kNpuNum, red1_a, red1_a);
                            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, red1_a, red1_a, f32_bits(cfg.l2_eps));
                            emit_rsqrt_fp32(st, 1u, 1u, red1_a, red1_a);
                            if (sg.is_q) {
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, red1_a, red1_a, f32_bits(q_scale));
                            }
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, red16_a, red1_a);
                            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, d16, head_16_tmp, head_16_tmp, red16_a);
                            unpack_16_to_col(qk_col_tmp, head_16_tmp, d16);
                            emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, D, sg.dst_lmem + hl * D * 4u, qk_col_tmp);
                        } else {
                            emit_wc_ts_2d(st, TiuPrec::Fp32, kNpuNum, v16, sg.dst_lmem + hl * head_v16_f_sz, h_c16);
                        }
                    }
                };

                load_seg(0u);
                for (size_t si = 0; si < segs.size(); ++si) {
                    st.parallel_begin();
                    if (si + 1u < segs.size()) load_seg(si + 1u);
                    if (si > 0u) store_seg_state(si - 1u);
                    compute_seg(si);
                    st.parallel_end();
                }
                store_seg_state(segs.size() - 1u);

                // Phase A2: Vectorized gates (exp(g) & sigmoid(beta)) -> 64B-aligned LMEM scalars
                auto unpack_scalars_64b = [&](uint32_t src_vec, uint32_t dst_base) {
                    ArDesc a;
                    a.tsk_eu_typ = ArEuType::Copy;
                    a.tsk_opd_num = 1;
                    a.opt_res0_prec = TiuPrec::Fp32;
                    a.opt_opd0_prec = TiuPrec::Fp32;
                    a.short_res0_str = ShortStride::UserStride;
                    a.short_opd0_str = ShortStride::UserStride;
                    a.res0_n = 1; a.res0_c = 1; a.res0_h = static_cast<uint16_t>(h_per_core); a.res0_w = 1;
                    a.res0_addr = dst_base;
                    a.opd0_addr = src_vec;
                    a.res0_h_str = 16; a.res0_w_str = 1;
                    a.opd0_h_str = 1; a.opd0_w_str = 1;
                    st.emit_ar(a);
                };
                st.emit_dma_tensor(make_s2l_2d(1u, h_per_core, H, DmaFormat::Fp32,
                                               cfg.tag_ssm_a, cfg.offset_ssm_a + static_cast<uint64_t>(h0) * 4ULL, g_na));
                st.emit_dma_tensor(make_s2l_2d(1u, h_per_core, H, DmaFormat::Fp32,
                                               cfg.tag_dt_bias, cfg.offset_dt_bias + static_cast<uint64_t>(h0) * 4ULL, g_dt));
                st.emit_dma_tensor(make_s2l_2d(1u, h_per_core, H, DmaFormat::Bf16,
                                               tag_alpha, cfg.offset_alpha + static_cast<uint64_t>(h0) * 2ULL, g_in_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, h_per_core, g_xf, g_in_bf);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, h_per_core, g_xf, g_xf, g_dt);
                emit_lmem_fp32_softplus(st, 1u, h_per_core, g_xf, g_outf, t0, t1, t2, t3, t4);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, h_per_core, g_outf, g_outf, g_na);
                if (cfg.has_decay_clamp) {
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, 1u, h_per_core, g_outf, g_outf, f32_bits(cfg.decay_min));
                    emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, 1u, h_per_core, g_outf, g_outf, f32_bits(0.0f));
                }
                emit_lmem_fp32_exp(st, 1u, h_per_core, g_outf, g_outf, t0, t1, t2);
                unpack_scalars_64b(g_outf, eg_sc_base);

                for (uint32_t stp = 0; stp < R; ++stp) {
                    st.emit_dma_tensor(make_s2l_2d(
                        1u, h_per_core, R * H, DmaFormat::Bf16, tag_beta,
                        cfg.offset_beta + static_cast<uint64_t>(stp * H + h0) * 2ULL, g_in_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, h_per_core, g_xf, g_in_bf);
                    emit_lmem_fp32_sigmoid(st, 1u, h_per_core, g_xf, g_outf, t0, t1, t2, t3);
                    unpack_scalars_64b(g_outf, bt_sc_base + stp * h_per_core * 64u);
                }

                // Phase B: 3-slot pipelined Fused Stage 4 (R-step Householder) + 16-lane Stage 5!
                auto load_head = [&](uint32_t hl, uint32_t slot) {
                    const uint32_t hh = h0 + hl;
                    const uint64_t state_off = cfg.offset_rec_state + static_cast<uint64_t>(hh) * rec_head_stride;
                    const uint64_t g_off = cfg.offset_g_out + static_cast<uint64_t>(hh) * V * 2ULL;
                    const uint64_t nw_off = cfg.offset_ssm_norm + static_cast<uint64_t>(hh) * V * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(V, D, D, DmaFormat::Fp32, cfg.tag_rec_state, state_off, s_ring[slot]));
                    st.emit_dma_tensor(make_s2l_2d(v16, kNpuNum, kNpuNum, DmaFormat::Bf16, tag_g_out, g_off, g_ring[slot]));
                    st.emit_dma_tensor(make_s2l_2d(v16, kNpuNum, kNpuNum, DmaFormat::Fp32, cfg.tag_ssm_norm, nw_off, nw_ring[slot]));
                };
                auto store_head = [&](uint32_t hl, uint32_t slot) {
                    const uint32_t hh = h0 + hl;
                    const uint64_t state_off = cfg.offset_rec_state + static_cast<uint64_t>(hh) * rec_head_stride;
                    const uint64_t out_off = cfg.offset_out + static_cast<uint64_t>(hh) * V * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(v16, kNpuNum, kNpuNum, DmaFormat::Bf16, out_ring[slot], tag_out, out_off));
                    st.emit_dma_tensor(make_l2s_2d(V, D, D, DmaFormat::Fp32, s_ring[slot], cfg.tag_rec_state, state_off));
                };
                auto compute_head = [&](uint32_t hl, uint32_t slot) {
                    const uint32_t s_mat = s_ring[slot];
                    // 1. Decay S_T *= exp_g
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, sc_bc, eg_sc_base + hl * 64u);
                    emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, V, D, s_mat, s_mat, sc_bc);

                    // 2. R Householder steps
                    for (uint32_t stp = 0; stp < R; ++stp) {
                        emit_lane_bcast(st, TiuPrec::Fp32, D, kv_bc, k_out_lmem[stp] + hl * D * 4u);
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, V, D, ds_mat, s_mat, kv_bc);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, V, D, mem_col, ds_mat);

                        unpack_16_to_col(v_col, v_out_lmem[stp] + hl * head_v16_f_sz, v16);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, V, 1u, d_col, v_col, mem_col);

                        emit_lane_bcast(st, TiuPrec::Fp32, 1u, sc_bc, bt_sc_base + (stp * h_per_core + hl) * 64u);
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, V, 1u, d_col, d_col, sc_bc);

                        emit_ar_outer_mul(st, TiuPrec::Fp32, V, D, ds_mat, d_col, kv_bc);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, V, D, s_mat, s_mat, ds_mat);
                    }

                    // 3. Readout: o = S_T @ q -> [V, 1] -> pack [16, v16]
                    emit_lane_bcast(st, TiuPrec::Fp32, D, kv_bc, q_out_lmem + hl * D * 4u);
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, V, D, ds_mat, s_mat, kv_bc);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, V, D, d_col, ds_mat);
                    pack_col_to_16(o_16, d_col, v16);

                    // 4. 16-lane Stage 5: gated = o * silu(g_out); out = rmsnorm(gated, eps) * ssm_norm
                    emit_wc_ts_2d(st, TiuPrec::Bf16, kNpuNum, v16, g_16_bf, g_ring[slot]);
                    emit_wc_ts_2d(st, TiuPrec::Fp32, kNpuNum, v16, nw_16, nw_ring[slot]);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, v16, g_f, g_16_bf);
                    emit_lmem_fp32_sigmoid(st, kNpuNum, v16, g_f, sig_f, st0, st1, st2, st3);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, v16, g_f, g_f, sig_f);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, v16, o_16, o_16, g_f);

                    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, kNpuNum, v16, s5_red16, o_16);
                    emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, kNpuNum, s5_red1, s5_red16);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, kNpuNum, s5_red1, s5_red1);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, s5_red1, s5_red1, f32_bits(inv_v));
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, s5_red1, s5_red1, f32_bits(cfg.rms_eps));
                    emit_rsqrt_fp32(st, 1u, 1u, s5_red1, s5_red1);
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, s5_red16, s5_red1);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, v16, o_16, o_16, s5_red16);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, v16, o_16, o_16, nw_16);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, v16, out_16_bf, o_16);
                    emit_wc_ts_2d(st, TiuPrec::Bf16, v16, kNpuNum, out_ring[slot], out_16_bf);
                };

                load_head(0u, 0u);
                for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                    const uint32_t cur_slot = hl % 3u;
                    const uint32_t next_slot = (hl + 1u) % 3u;
                    const uint32_t prev_slot = (hl + 2u) % 3u;
                    st.parallel_begin();
                    if (hl + 1u < h_per_core) load_head(hl + 1u, next_slot);
                    if (hl > 0u) store_head(hl - 1u, prev_slot);
                    compute_head(hl, cur_slot);
                    st.parallel_end();
                }
                store_head(h_per_core - 1u, (h_per_core - 1u) % 3u);
            }

            if (cfg.emit_end_barrier) {
                cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
            }
            return needed_lmem;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 1 + 3: Depthwise Causal Conv1d (k=4) + SiLU + L2Norm (Q & K)
    //   Processes each core's owned heads directly into head-major q_act, k_act, v_act!
    //   - q_act: [H, M * R, D] BF16 when use_wy (0 on steps 0..R-2, q[t] on step R-1)
    //            [H, M, D] FP32 when !use_wy
    //   - k_act: [H, M * R, D] FP32 (step-interleaved per token: tok*R + step)
    //   - v_act: [H, M * R, V] FP32 (step-interleaved per token: tok*R + step)
    // ------------------------------------------------------------------------
    {
        if (is_decode) {
            // Decode (n_seq_tokens == 1, possibly n_seqs >= 1):
            // Process per head & step in FP32 directly in LMEM!
            uint32_t cur = 0;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t r_sz = lmem_bytes(1u, D, TiuPrec::Fp32);
            const uint32_t bf_sz = lmem_bytes(1u, D, TiuPrec::Bf16);
            const uint32_t r0 = alloc(r_sz), r1 = alloc(r_sz), r2 = alloc(r_sz), r3 = alloc(r_sz);
            const uint32_t x_bf = alloc(bf_sz);
            const uint32_t w_buf[4] = {alloc(r_sz), alloc(r_sz), alloc(r_sz), alloc(r_sz)};
            const uint32_t acc = alloc(r_sz), prod = alloc(r_sz);
            const uint32_t t0 = alloc(r_sz), t1 = alloc(r_sz), t2 = alloc(r_sz), t3 = alloc(r_sz);
            const uint32_t red = alloc(lmem_bytes(1u, 1u, TiuPrec::Fp32));
            peak_lmem = std::max(peak_lmem, cur);

            for (uint32_t c = 0; c < num_cores; ++c) {
                auto& st = cmd_buf.core(c);
                for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                    const uint32_t hh = c * h_per_core + hl;

                    auto run_conv_head = [&](uint32_t width, uint32_t ch_off,
                                             uint8_t in_tag, uint64_t in_base, uint32_t in_row_stride, uint32_t in_col_off,
                                             uint64_t out_base, uint64_t out_slot_stride,
                                             bool do_l2, bool apply_q_scale) {
                        for (uint32_t k = 0; k < 4u; ++k) {
                            const uint64_t woff = cfg.offset_conv_w +
                                                  (static_cast<uint64_t>(k) * channels + ch_off) * 4ULL;
                            st.emit_dma_tensor(make_s2l_2d(1u, width, width, DmaFormat::Fp32,
                                                           cfg.tag_conv_w, woff, w_buf[k]));
                        }
                        for (uint32_t s = 0; s < cfg.n_seqs; ++s) {
                            const uint64_t s_base = cfg.offset_conv_state +
                                                    static_cast<uint64_t>(s) * cfg.conv_state_slot_stride;
                            auto st_off = [&](uint32_t row) {
                                return s_base + (static_cast<uint64_t>(row) * channels + ch_off) * 4ULL;
                            };
                            st.emit_dma_tensor(make_s2l_2d(1u, width, width, DmaFormat::Fp32, cfg.tag_conv_state, st_off(1), r0));
                            st.emit_dma_tensor(make_s2l_2d(1u, width, width, DmaFormat::Fp32, cfg.tag_conv_state, st_off(2), r1));
                            st.emit_dma_tensor(make_s2l_2d(1u, width, width, DmaFormat::Fp32, cfg.tag_conv_state, st_off(3), r2));
                            const uint64_t in_off = in_base +
                                                    (static_cast<uint64_t>(s) * in_row_stride + in_col_off) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(1u, width, width, DmaFormat::Bf16, in_tag, in_off, x_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, width, r3, x_bf);

                            // Save shifted conv state rows 1, 2, 3
                            st.emit_dma_tensor(make_l2s_2d(1u, width, width, DmaFormat::Fp32, r1, cfg.tag_conv_state, st_off(1)));
                            st.emit_dma_tensor(make_l2s_2d(1u, width, width, DmaFormat::Fp32, r2, cfg.tag_conv_state, st_off(2)));
                            st.emit_dma_tensor(make_l2s_2d(1u, width, width, DmaFormat::Fp32, r3, cfg.tag_conv_state, st_off(3)));

                            const uint32_t rs[4] = {r0, r1, r2, r3};
                            for (uint32_t k = 0; k < 4u; ++k) {
                                if (k == 0) {
                                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, width, acc, rs[k], w_buf[k]);
                                } else {
                                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, width, prod, rs[k], w_buf[k]);
                                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, width, acc, acc, prod);
                                }
                            }
                            emit_lmem_fp32_sigmoid(st, 1u, width, acc, prod, t0, t1, t2, t3);
                            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, width, acc, acc, prod);

                            if (do_l2) {
                                emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, 1u, width, red, acc);
                                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, red, red, f32_bits(cfg.l2_eps));
                                emit_rsqrt_fp32(st, 1u, 1u, red, red);
                                if (apply_q_scale) {
                                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, red, red, f32_bits(q_scale));
                                }
                                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, 1u, width, acc, acc, red);
                            }
                            st.emit_dma_tensor(make_l2s_2d(1u, width, width, DmaFormat::Fp32, acc, cfg.tag_act,
                                                           out_base + static_cast<uint64_t>(s) * out_slot_stride));
                        }
                    };

                    // Q: ch = hh * D -> q_act[hh, s, D]
                    run_conv_head(D, hh * D, tag_q_in, cfg.offset_q_in, q_dim, hh * D,
                                  cfg.offset_q_act + static_cast<uint64_t>(hh) * cfg.M * D * 4ULL,
                                  static_cast<uint64_t>(D) * 4ULL, /*do_l2=*/true, /*apply_q_scale=*/true);
                    // K: step stp in 0..R-1, ch = q_dim + (stp * H + hh) * D -> k_act[hh, s*R + stp, D]
                    for (uint32_t stp = 0; stp < R; ++stp) {
                        const uint32_t k_col = (stp * H + hh) * D;
                        run_conv_head(D, q_dim + k_col, tag_k_in, cfg.offset_k_in, k_dim, k_col,
                                      cfg.offset_k_act + (static_cast<uint64_t>(hh) * cfg.M * R + stp) * D * 4ULL,
                                      static_cast<uint64_t>(R) * D * 4ULL, /*do_l2=*/true, /*apply_q_scale=*/false);
                    }
                    // V: step stp in 0..R-1, ch = q_dim + k_dim + (stp * H + hh) * V -> v_act[hh, s*R + stp, V]
                    for (uint32_t stp = 0; stp < R; ++stp) {
                        const uint32_t v_col = (stp * H + hh) * V;
                        run_conv_head(V, q_dim + k_dim + v_col, tag_v_in, cfg.offset_v_in, v_dim, v_col,
                                      cfg.offset_v_act + (static_cast<uint64_t>(hh) * cfg.M * R + stp) * V * 4ULL,
                                      static_cast<uint64_t>(R) * V * 4ULL, /*do_l2=*/false, /*apply_q_scale=*/false);
                    }
                }
            }
        } else {
            // Prefill (M > 1, n_seqs == 1): process 1 head width (D or V) at a time in tm-row tiles!
            uint32_t tm_cap = std::min<uint32_t>(cfg.M, 128u);
            auto calc_s1 = [&](uint32_t tm) -> uint32_t {
                const uint32_t f_sz = lmem_bytes(tm, D, TiuPrec::Fp32);
                const uint32_t bf_sz = lmem_bytes(tm, D, TiuPrec::Bf16);
                return 2u * bf_sz + 7u * f_sz + lmem_bytes(tm, 1u, TiuPrec::Fp32) +
                       lmem_bytes(1u, D, TiuPrec::Fp32) + 4u * lmem_bytes(kNpuNum, D, TiuPrec::Fp32) +
                       lmem_bytes(4u, D, TiuPrec::Fp32);
            };
            while (tm_cap > 16u && calc_s1(tm_cap) > kLaneSize) tm_cap /= 2u;
            if (calc_s1(tm_cap) > kLaneSize) {
                throw std::runtime_error("emit_gdp_core_4core: prefill conv LMEM overflow");
            }
            uint32_t cur = 0;
            auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
            const uint32_t f_sz = lmem_bytes(tm_cap, D, TiuPrec::Fp32);
            const uint32_t bf_sz = lmem_bytes(tm_cap, D, TiuPrec::Bf16);
            const uint32_t x_bf = alloc(bf_sz);
            const uint32_t z_bf = alloc(bf_sz);
            const uint32_t r0 = alloc(f_sz), r1 = alloc(f_sz), r2 = alloc(f_sz), r3 = alloc(f_sz);
            const uint32_t acc = alloc(f_sz), prod = alloc(f_sz);
            const uint32_t t0 = r0, t1 = r1, t2 = r2, t3 = r3; // Reused for sigmoid after MAC!
            const uint32_t red = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
            const uint32_t w0 = alloc(lmem_bytes(1u, D, TiuPrec::Fp32));
            uint32_t w_bc[4];
            for (uint32_t k = 0; k < 4u; ++k) w_bc[k] = alloc(lmem_bytes(kNpuNum, D, TiuPrec::Fp32));
            const uint32_t st4 = alloc(lmem_bytes(4u, D, TiuPrec::Fp32));
            peak_lmem = std::max(peak_lmem, cur);

            const uint64_t core_cbuf_stride = align_up_sz(static_cast<size_t>(3u + cfg.M) * D * 2u, 256u);

            for (uint32_t c = 0; c < num_cores; ++c) {
                auto& st = cmd_buf.core(c);
                const uint64_t my_cbuf = cfg.offset_conv_buf + c * core_cbuf_stride;
                if (use_wy) {
                    emit_ar_zero_bf16(st, tm_cap, D, z_bf);
                }

                auto run_prefill_conv = [&](uint32_t width, uint32_t ch_off,
                                            uint8_t in_tag, uint64_t in_base, uint32_t in_row_stride, uint32_t in_col_off,
                                            uint64_t out_base, uint32_t out_row_stride_elems,
                                            bool do_l2, bool apply_q_scale, bool store_wy_q_bf16) {
                    // Load 4 conv weights & lane-broadcast
                    for (uint32_t k = 0; k < 4u; ++k) {
                        const uint64_t woff = cfg.offset_conv_w +
                                              (static_cast<uint64_t>(k) * channels + ch_off) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(1u, width, width, DmaFormat::Fp32, cfg.tag_conv_w, woff, w0));
                        emit_lane_bcast(st, TiuPrec::Fp32, width, w_bc[k], w0);
                    }
                    // Copy 3 history rows from conv_state[1..3] into my_cbuf[0..2] (BF16)
                    for (uint32_t k = 0; k < 3u; ++k) {
                        const uint64_t soff = cfg.offset_conv_state +
                                              (static_cast<uint64_t>(k + 1u) * channels + ch_off) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(1u, width, width, DmaFormat::Fp32, cfg.tag_conv_state, soff, w0));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, width, x_bf, w0);
                        st.emit_dma_tensor(make_l2s_2d(1u, width, width, DmaFormat::Bf16, x_bf,
                                                       cfg.tag_act, my_cbuf + static_cast<uint64_t>(k) * width * 2ULL));
                    }
                    // Copy M input rows into my_cbuf[3..3+M-1]
                    for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_cap) {
                        const uint32_t tm = std::min(tm_cap, cfg.M - m0);
                        const uint64_t ioff = in_base + (static_cast<uint64_t>(m0) * in_row_stride + in_col_off) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(tm, width, in_row_stride, DmaFormat::Bf16, in_tag, ioff, x_bf));
                        st.emit_dma_tensor(make_l2s_2d(tm, width, width, DmaFormat::Bf16, x_bf,
                                                       cfg.tag_act, my_cbuf + static_cast<uint64_t>(3u + m0) * width * 2ULL));
                    }
                    // Save last 3 rows of my_cbuf into conv_state[1..3] (FP32)
                    st.emit_dma_tensor(make_s2l_2d(3u, width, width, DmaFormat::Bf16, cfg.tag_act,
                                                   my_cbuf + static_cast<uint64_t>(cfg.M) * width * 2ULL, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 3u, width, st4, x_bf);
                    st.emit_dma_tensor(make_l2s_2d(3u, width, channels, DmaFormat::Fp32, st4,
                                                   cfg.tag_conv_state,
                                                   cfg.offset_conv_state + (static_cast<uint64_t>(1u) * channels + ch_off) * 4ULL));

                    // Run causal k=4 conv + SiLU + optional L2-norm across [0..M)
                    for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_cap) {
                        const uint32_t tm = std::min(tm_cap, cfg.M - m0);
                        const uint32_t rs[4] = {r0, r1, r2, r3};
                        for (uint32_t k = 0; k < 4u; ++k) {
                            st.emit_dma_tensor(make_s2l_2d(tm, width, width, DmaFormat::Bf16, cfg.tag_act,
                                                           my_cbuf + static_cast<uint64_t>(m0 + k) * width * 2ULL, x_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, width, rs[k], x_bf);
                        }
                        for (uint32_t k = 0; k < 4u; ++k) {
                            if (k == 0) {
                                emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, width, acc, rs[k], w_bc[k]);
                            } else {
                                emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, width, prod, rs[k], w_bc[k]);
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, width, acc, acc, prod);
                            }
                        }
                        emit_lmem_fp32_sigmoid(st, tm, width, acc, prod, t0, t1, t2, t3);
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, width, acc, acc, prod);

                        if (do_l2) {
                            emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, tm, width, red, acc);
                            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(cfg.l2_eps));
                            emit_rsqrt_fp32(st, tm, 1u, red, red);
                            if (apply_q_scale) {
                                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(q_scale));
                            }
                            emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, width, acc, acc, red);
                        }

                        if (store_wy_q_bf16) {
                            // Store zero into steps 0..R-2 and q[t] into step R-1 (BF16)
                            for (uint32_t stp = 0; stp + 1u < R; ++stp) {
                                st.emit_dma_tensor(make_l2s_2d(tm, width, out_row_stride_elems, DmaFormat::Bf16,
                                                               z_bf, cfg.tag_act,
                                                               out_base + (static_cast<uint64_t>(m0) * R + stp) * width * 2ULL));
                            }
                            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, width, x_bf, acc);
                            st.emit_dma_tensor(make_l2s_2d(tm, width, out_row_stride_elems, DmaFormat::Bf16,
                                                           x_bf, cfg.tag_act,
                                                           out_base + (static_cast<uint64_t>(m0) * R + (R - 1u)) * width * 2ULL));
                        } else {
                            st.emit_dma_tensor(make_l2s_2d(tm, width, out_row_stride_elems, DmaFormat::Fp32,
                                                           acc, cfg.tag_act,
                                                           out_base + static_cast<uint64_t>(m0) * out_row_stride_elems * 4ULL));
                        }
                    }
                };

                for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                    const uint32_t hh = c * h_per_core + hl;
                    if (use_wy) {
                        run_prefill_conv(D, hh * D, tag_q_in, cfg.offset_q_in, q_dim, hh * D,
                                         cfg.offset_q_act + static_cast<uint64_t>(hh) * cfg.M * R * D * 2ULL,
                                         R * D, /*do_l2=*/true, /*apply_q_scale=*/true, /*store_wy_q_bf16=*/true);
                    } else {
                        run_prefill_conv(D, hh * D, tag_q_in, cfg.offset_q_in, q_dim, hh * D,
                                         cfg.offset_q_act + static_cast<uint64_t>(hh) * cfg.M * D * 4ULL,
                                         D, /*do_l2=*/true, /*apply_q_scale=*/true, /*store_wy_q_bf16=*/false);
                    }
                    for (uint32_t stp = 0; stp < R; ++stp) {
                        const uint32_t k_col = (stp * H + hh) * D;
                        run_prefill_conv(D, q_dim + k_col, tag_k_in, cfg.offset_k_in, k_dim, k_col,
                                         cfg.offset_k_act + (static_cast<uint64_t>(hh) * cfg.M * R + stp) * D * 4ULL,
                                         R * D, /*do_l2=*/true, /*apply_q_scale=*/false, false);
                    }
                    for (uint32_t stp = 0; stp < R; ++stp) {
                        const uint32_t v_col = (stp * H + hh) * V;
                        run_prefill_conv(V, q_dim + k_dim + v_col, tag_v_in, cfg.offset_v_in, v_dim, v_col,
                                         cfg.offset_v_act + (static_cast<uint64_t>(hh) * cfg.M * R + stp) * V * 4ULL,
                                         R * V, /*do_l2=*/false, /*apply_q_scale=*/false, false);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2: Gates (g & beta) per core's owned heads
    //   - beta_buf[hh, m * R + stp] = sigmoid(beta_in[m, stp * H + hh])
    //   - g_buf:
    //       if use_wy: g_buf[hh, m * R + 0] = g[m, hh], steps 1..R-1 = 0.0f
    //       else:      g_buf[hh, m] = exp(g[m, hh])
    // ------------------------------------------------------------------------
    {
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 256u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t a_bf = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Bf16));
        const uint32_t a_f = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t z_f = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t t0 = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t t1 = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t t2 = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t t3 = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t t4 = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t sc0 = alloc(lmem_bytes(1u, 1u, TiuPrec::Fp32));
        const uint32_t dt_bc = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        const uint32_t sa_bc = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            if (use_wy) emit_ar_zero_f32(st, tm_cap, 1u, z_f);

            for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                const uint32_t hh = c * h_per_core + hl;
                st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_dt_bias, cfg.offset_dt_bias + hh * 4ULL, sc0));
                emit_lane_bcast(st, TiuPrec::Fp32, 1u, dt_bc, sc0);
                st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_ssm_a, cfg.offset_ssm_a + hh * 4ULL, sc0));
                emit_lane_bcast(st, TiuPrec::Fp32, 1u, sa_bc, sc0);

                for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, cfg.M - m0);
                    // Alpha -> g = [clamp(]softplus(alpha + dt_bias) * ssm_a[, decay_min, 0)]
                    st.emit_dma_tensor(make_s2l_2d(tm, 1u, H, DmaFormat::Bf16, tag_alpha,
                                                   cfg.offset_alpha + (static_cast<uint64_t>(m0) * H + hh) * 2ULL, a_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, 1u, a_f, a_bf);
                    emit_ar_bcast_cw(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, a_f, a_f, dt_bc);
                    emit_lmem_fp32_softplus(st, tm, 1u, a_f, a_f, t0, t1, t2, t3, t4);
                    emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, a_f, a_f, sa_bc);
                    if (cfg.has_decay_clamp) {
                        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, 1u, a_f, a_f, f32_bits(cfg.decay_min));
                        emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tm, 1u, a_f, a_f, f32_bits(0.0f));
                    }
                    if (use_wy) {
                        const uint64_t gbase = cfg.offset_g_buf + static_cast<uint64_t>(hh) * cfg.M * R * 4ULL;
                        st.emit_dma_tensor(make_l2s_2d(tm, 1u, R, DmaFormat::Fp32, a_f, cfg.tag_act,
                                                       gbase + static_cast<uint64_t>(m0) * R * 4ULL));
                        for (uint32_t stp = 1u; stp < R; ++stp) {
                            st.emit_dma_tensor(make_l2s_2d(tm, 1u, R, DmaFormat::Fp32, z_f, cfg.tag_act,
                                                           gbase + (static_cast<uint64_t>(m0) * R + stp) * 4ULL));
                        }
                    } else {
                        emit_lmem_fp32_exp(st, tm, 1u, a_f, a_f, t0, t1, t2);
                        const uint64_t gbase = cfg.offset_g_buf + static_cast<uint64_t>(hh) * cfg.M * 4ULL;
                        st.emit_dma_tensor(make_l2s_2d(tm, 1u, 1u, DmaFormat::Fp32, a_f, cfg.tag_act,
                                                       gbase + static_cast<uint64_t>(m0) * 4ULL));
                    }

                    // Beta -> sigmoid(beta_in)
                    const uint64_t bbase = cfg.offset_beta_buf + static_cast<uint64_t>(hh) * cfg.M * R * 4ULL;
                    for (uint32_t stp = 0; stp < R; ++stp) {
                        st.emit_dma_tensor(make_s2l_2d(tm, 1u, R * H, DmaFormat::Bf16, tag_beta,
                                                       cfg.offset_beta + (static_cast<uint64_t>(m0) * R * H + stp * H + hh) * 2ULL, a_bf));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, 1u, a_f, a_bf);
                        emit_lmem_fp32_sigmoid(st, tm, 1u, a_f, a_f, t0, t1, t2, t3);
                        st.emit_dma_tensor(make_l2s_2d(tm, 1u, R, DmaFormat::Fp32, a_f, cfg.tag_act,
                                                       bbase + (static_cast<uint64_t>(m0) * R + stp) * 4ULL));
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4: Active [V, D] Gated DeltaProduct Recurrence
    //   - !use_wy (Decode / M <= 8): Pure-FP32 LMEM-resident sequential recurrence
    //   - use_wy (Prefill M > 8): 64-step Chunkwise WY with sMM2 Tensor Core!
    // ------------------------------------------------------------------------
    if (!use_wy) {
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t s_mat = alloc(lmem_bytes(V, D, TiuPrec::Fp32));
        const uint32_t ds_mat = alloc(lmem_bytes(V, D, TiuPrec::Fp32));
        const uint32_t kv_row0 = alloc(lmem_bytes(1u, D, TiuPrec::Fp32));
        const uint32_t kv_bc = alloc(lmem_bytes(kNpuNum, D, TiuPrec::Fp32));
        const uint32_t v_col = alloc(lmem_bytes(V, 1u, TiuPrec::Fp32));
        const uint32_t mem_col = alloc(lmem_bytes(V, 1u, TiuPrec::Fp32));
        const uint32_t d_col = alloc(lmem_bytes(V, 1u, TiuPrec::Fp32));
        const uint32_t o_row = alloc(lmem_bytes(1u, V, TiuPrec::Fp32));
        const uint32_t sc0 = alloc(lmem_bytes(1u, 1u, TiuPrec::Fp32));
        const uint32_t sc_bc = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                const uint32_t hh = c * h_per_core + hl;
                for (uint32_t seq = 0; seq < cfg.n_seqs; ++seq) {
                    const uint64_t state_off = cfg.offset_rec_state +
                                               static_cast<uint64_t>(seq) * cfg.rec_state_slot_stride +
                                               static_cast<uint64_t>(hh) * rec_head_stride;
                    st.emit_dma_tensor(make_s2l_2d(V, D, D, DmaFormat::Fp32, cfg.tag_rec_state, state_off, s_mat));

                    for (uint32_t t = 0; t < n_seq_tokens; ++t) {
                        const uint32_t m_idx = seq * n_seq_tokens + t;
                        // 1. Decay S_T *= exp_g (step 0 ONLY!)
                        const uint64_t g_off = cfg.offset_g_buf +
                                               (static_cast<uint64_t>(hh) * cfg.M + m_idx) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act, g_off, sc0));
                        emit_lane_bcast(st, TiuPrec::Fp32, 1u, sc_bc, sc0);
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, V, D, s_mat, s_mat, sc_bc);

                        // 2. R Householder steps
                        for (uint32_t stp = 0; stp < R; ++stp) {
                            const uint64_t step_idx = static_cast<uint64_t>(hh) * cfg.M * R + m_idx * R + stp;
                            st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act,
                                                           cfg.offset_k_act + step_idx * D * 4ULL, kv_row0));
                            emit_lane_bcast(st, TiuPrec::Fp32, D, kv_bc, kv_row0);
                            emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, V, D, ds_mat, s_mat, kv_bc);
                            emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, V, D, mem_col, ds_mat);

                            st.emit_dma_tensor(make_s2l_2d(V, 1u, 1u, DmaFormat::Fp32, cfg.tag_act,
                                                           cfg.offset_v_act + step_idx * V * 4ULL, v_col));
                            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, V, 1u, d_col, v_col, mem_col);

                            st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32, cfg.tag_act,
                                                           cfg.offset_beta_buf + step_idx * 4ULL, sc0));
                            emit_lane_bcast(st, TiuPrec::Fp32, 1u, sc_bc, sc0);
                            emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, V, 1u, d_col, d_col, sc_bc);

                            emit_ar_outer_mul(st, TiuPrec::Fp32, V, D, ds_mat, d_col, kv_bc);
                            emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, V, D, s_mat, s_mat, ds_mat);
                        }

                        // 3. Readout after final Householder step: o = S_T @ q (q already scaled by 1/sqrt(D))
                        const uint64_t q_off = cfg.offset_q_act +
                                               (static_cast<uint64_t>(hh) * cfg.M + m_idx) * D * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(1u, D, D, DmaFormat::Fp32, cfg.tag_act, q_off, kv_row0));
                        emit_lane_bcast(st, TiuPrec::Fp32, D, kv_bc, kv_row0);
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, V, D, ds_mat, s_mat, kv_bc);
                        emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, V, D, d_col, ds_mat);
                        emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, V, o_row, d_col);

                        const uint64_t o_off = cfg.offset_o_buf +
                                               (static_cast<uint64_t>(hh) * cfg.M + m_idx) * V * 4ULL;
                        st.emit_dma_tensor(make_l2s_2d(1u, V, V, DmaFormat::Fp32, o_row, cfg.tag_act, o_off));
                    }

                    st.emit_dma_tensor(make_l2s_2d(V, D, D, DmaFormat::Fp32, s_mat, cfg.tag_rec_state, state_off));
                }
            }
        }
    } else {
        // Chunkwise WY DeltaProduct (C = 64 steps, total_steps = M * R)
        const uint32_t C = kGdnWyChunkSize; // 64
        const auto wy_l = plan_gdn_wy_const_layout(C);
        const uint32_t total_steps = cfg.M * R;
        const uint32_t num_chunks = div_up(total_steps, C);

        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t cc_f = lmem_bytes(C, C, TiuPrec::Fp32);
        const uint32_t cc_bf = lmem_bytes(C, C, TiuPrec::Bf16);
        const uint32_t cd_f = lmem_bytes(C, D, TiuPrec::Fp32);
        const uint32_t cd_bf = lmem_bytes(C, D, TiuPrec::Bf16);
        const uint32_t cv_f = lmem_bytes(C, V, TiuPrec::Fp32);
        const uint32_t cv_bf = lmem_bytes(C, V, TiuPrec::Bf16);
        const uint32_t vc_bf = lmem_bytes(V, C, TiuPrec::Bf16);
        const uint32_t vd_f = lmem_bytes(V, D, TiuPrec::Fp32);
        const uint32_t vd_bf = lmem_bytes(V, D, TiuPrec::Bf16);

        const uint32_t m_tril = alloc(cc_f);
        const uint32_t m_stril = alloc(cc_f);
        const uint32_t m_eye = alloc(cc_f);
        uint32_t m_blk[6];
        for (int lvl = 0; lvl < 6; ++lvl) m_blk[lvl] = alloc(cc_f);
        const uint32_t m_last = alloc(lmem_bytes(1u, C, TiuPrec::Fp32));

        const uint32_t s_mat = alloc(vd_f);
        const uint32_t s_bf = alloc(vd_bf);
        const uint32_t ds_f = alloc(vd_f);

        const uint32_t q_bf = alloc(cd_bf);
        const uint32_t q_f = alloc(cd_f);
        const uint32_t k_f = alloc(cd_f);
        const uint32_t k_bf = alloc(cd_bf);
        const uint32_t kb_f = alloc(cd_f);
        const uint32_t w_f = alloc(cd_f);
        const uint32_t cd_bf0 = alloc(cd_bf);

        const uint32_t v_f = alloc(cv_f);
        const uint32_t u_f = alloc(cv_f);
        const uint32_t o_f = alloc(cv_f);
        const uint32_t cv_bf0 = alloc(cv_bf);
        const uint32_t vc_bf0 = alloc(vc_bf);

        const uint32_t qk_f = alloc(cc_f);
        const uint32_t cc_l = alloc(cc_f);
        const uint32_t cc_a = alloc(cc_f);
        const uint32_t cc_edg = alloc(cc_f);
        const uint32_t cc_t0 = alloc(cc_f);
        const uint32_t cc_t1 = alloc(cc_f);
        const uint32_t cc_t2 = alloc(cc_f);
        const uint32_t cc_bf0 = alloc(cc_bf);
        const uint32_t cc_bf1 = alloc(cc_bf);

        const uint32_t g_col = alloc(lmem_bytes(C, 1u, TiuPrec::Fp32));
        const uint32_t exp_g_col = alloc(lmem_bytes(C, 1u, TiuPrec::Fp32));
        const uint32_t exp_rel_g_col = alloc(lmem_bytes(C, 1u, TiuPrec::Fp32));
        const uint32_t bt_col = alloc(lmem_bytes(C, 1u, TiuPrec::Fp32));
        const uint32_t row1_f = alloc(lmem_bytes(1u, C, TiuPrec::Fp32));
        const uint32_t rowbc_f = alloc(lmem_bytes(kNpuNum, C, TiuPrec::Fp32));
        const uint32_t sc1_f = alloc(lmem_bytes(1u, 1u, TiuPrec::Fp32));
        const uint32_t scbc_f = alloc(lmem_bytes(kNpuNum, 1u, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);

            // Load static WY masks once per core
            st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, tag_wy_const, cfg.offset_wy_const + wy_l.tril_off, m_tril));
            st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, tag_wy_const, cfg.offset_wy_const + wy_l.stril_off, m_stril));
            st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, tag_wy_const, cfg.offset_wy_const + wy_l.eye_off, m_eye));
            for (int lvl = 0; lvl < 6; ++lvl) {
                st.emit_dma_tensor(make_s2l_2d(C, C, C, DmaFormat::Fp32, tag_wy_const,
                                               cfg.offset_wy_const + wy_l.mb_off[lvl], m_blk[lvl]));
            }
            st.emit_dma_tensor(make_s2l_2d(1u, C, C, DmaFormat::Fp32, tag_wy_const,
                                           cfg.offset_wy_const + wy_l.last_mask_off, m_last));

            for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                const uint32_t hh = c * h_per_core + hl;
                const uint64_t state_off = cfg.offset_rec_state + static_cast<uint64_t>(hh) * rec_head_stride;
                st.emit_dma_tensor(make_s2l_2d(V, D, D, DmaFormat::Fp32, cfg.tag_rec_state, state_off, s_mat));

                for (uint32_t ck = 0; ck < num_chunks; ++ck) {
                    const uint32_t step0 = ck * C;
                    const uint32_t clen = std::min(C, total_steps - step0);
                    const bool partial = (clen < C);
                    if (partial) {
                        emit_ar_zero_bf16(st, C, D, q_bf);
                        emit_ar_zero_f32(st, C, D, k_f);
                        emit_ar_zero_f32(st, C, V, v_f);
                        emit_ar_zero_f32(st, 1u, C, row1_f);
                        emit_ar_zero_f32(st, 1u, C, rowbc_f);
                    }
                    const uint64_t h_step = static_cast<uint64_t>(hh) * total_steps + step0;
                    st.emit_dma_tensor(make_s2l_2d(clen, D, D, DmaFormat::Bf16, cfg.tag_act,
                                                   cfg.offset_q_act + h_step * D * 2ULL, q_bf));
                    st.emit_dma_tensor(make_s2l_2d(clen, D, D, DmaFormat::Fp32, cfg.tag_act,
                                                   cfg.offset_k_act + h_step * D * 4ULL, k_f));
                    st.emit_dma_tensor(make_s2l_2d(clen, V, V, DmaFormat::Fp32, cfg.tag_act,
                                                   cfg.offset_v_act + h_step * V * 4ULL, v_f));
                    st.emit_dma_tensor(make_s2l_2d(1u, clen, clen, DmaFormat::Fp32, cfg.tag_act,
                                                   cfg.offset_g_buf + h_step * 4ULL, row1_f));
                    st.emit_dma_tensor(make_s2l_2d(1u, clen, clen, DmaFormat::Fp32, cfg.tag_act,
                                                   cfg.offset_beta_buf + h_step * 4ULL, rowbc_f));
                    emit_wc_ts_2d(st, TiuPrec::Fp32, C, 1u, bt_col, rowbc_f);

                    // 1. Prefix sum G_col[C, 1] = tril @ g^T
                    emit_lane_bcast(st, TiuPrec::Fp32, C, rowbc_f, row1_f);
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_t0, m_tril, rowbc_f);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, C, C, g_col, cc_t0);

                    // 2. exp_dG = exp(G_i - G_j) * tril
                    emit_wc_ts_2d(st, TiuPrec::Fp32, 1u, C, row1_f, g_col);
                    emit_lane_bcast(st, TiuPrec::Fp32, C, rowbc_f, row1_f);
                    emit_ar_outer_sub(st, TiuPrec::Fp32, C, C, cc_t0, g_col, rowbc_f);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_t0, cc_t0, m_tril);
                    emit_lmem_fp32_exp(st, C, C, cc_t0, cc_edg, cc_t0, cc_t1, cc_t2);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_edg, cc_edg, m_tril);

                    // 3. exp_G_col, exp_rel_g_col, exp_last
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, C, row1_f, row1_f, m_last);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, 1u, C, sc1_f, row1_f);
                    emit_lane_bcast(st, TiuPrec::Fp32, 1u, scbc_f, sc1_f);
                    emit_ar_rev_bcast_cw_sub(st, TiuPrec::Fp32, C, 1u, exp_rel_g_col, scbc_f, g_col);
                    emit_lmem_fp32_exp(st, C, 1u, g_col, exp_g_col, cc_t0, cc_t1, cc_t2);
                    emit_lmem_fp32_exp(st, C, 1u, exp_rel_g_col, exp_rel_g_col, cc_t0, cc_t1, cc_t2);
                    emit_lmem_fp32_exp(st, kNpuNum, 1u, scbc_f, scbc_f, cc_t0, cc_t1, cc_t2);

                    // 4. K_beta, V_beta, L = ((K_beta @ K^T) * exp_dG) * stril
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, k_bf, k_f);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, C, C, C, D, q_bf, k_bf, qk_f, TiuPrec::Fp32));
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, kb_f, k_f, bt_col);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, V, v_f, v_f, bt_col);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, kb_f);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, C, C, C, D, cd_bf0, k_bf, cc_l, TiuPrec::Fp32));
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_l, cc_l, cc_edg);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_l, cc_l, m_stril);

                    // 5. Block-recursive triangular inversion A = (I + L)^{-1}
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_t0, cc_l, m_blk[0]);
                    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, C, C, cc_a, m_eye, cc_t0);
                    for (int lvl = 1; lvl < 6; ++lvl) {
                        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, cc_t0, cc_l, m_blk[lvl]);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf0, cc_a);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf1, cc_t0);
                        st.emit_mm2(make_mm2(Mm2EuType::NN, C, C, C, C, cc_bf0, cc_bf1, cc_t1, TiuPrec::Fp32));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf1, cc_t1);
                        st.emit_mm2(make_mm2(Mm2EuType::NN, C, C, C, C, cc_bf1, cc_bf0, cc_t2, TiuPrec::Fp32));
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, C, C, cc_a, cc_a, cc_t2);
                    }

                    // 6. WY U = A @ V_beta [C, V], W = A @ (K_beta * exp_G) [C, D]
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf0, cc_a);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, V, cv_bf0, v_f);
                    st.emit_mm2(make_mm2(Mm2EuType::NN, C, V, C, V, cc_bf0, cv_bf0, u_f, TiuPrec::Fp32));

                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, kb_f, kb_f, exp_g_col);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, kb_f);
                    st.emit_mm2(make_mm2(Mm2EuType::NN, C, D, C, D, cc_bf0, cd_bf0, w_f, TiuPrec::Fp32));

                    // 7. U_corr = U - W @ S_T^T  ([C, D] @ [V, D]^T = [C, V])
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, V, D, s_bf, s_mat);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, w_f);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, C, V, V, D, cd_bf0, s_bf, o_f, TiuPrec::Fp32));
                    emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, C, V, u_f, u_f, o_f);

                    // 8. Output O = (M_att @ U_corr) + (Q_g @ S_T^T)
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, C, C, qk_f, qk_f, cc_edg);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, C, cc_bf0, qk_f);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, V, cv_bf0, u_f);
                    st.emit_mm2(make_mm2(Mm2EuType::NN, C, V, C, V, cc_bf0, cv_bf0, o_f, TiuPrec::Fp32));

                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, C, D, q_f, q_bf);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, q_f, q_f, exp_g_col);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, q_f);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, C, V, V, D, cd_bf0, s_bf, o_f, TiuPrec::Fp32, /*accum=*/true));
                    st.emit_dma_tensor(make_l2s_2d(clen, V, V, DmaFormat::Fp32, o_f, cfg.tag_act,
                                                   cfg.offset_o_buf + h_step * V * 4ULL));

                    // 9. State update: S_T = S_T * exp_last + U_corr^T @ (K * exp_rel_g)
                    emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, V, D, s_mat, s_mat, scbc_f);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, C, D, kb_f, k_f, exp_rel_g_col);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, C, D, cd_bf0, kb_f);
                    emit_wc_ts_2d(st, TiuPrec::Bf16, V, C, vc_bf0, cv_bf0);
                    st.emit_mm2(make_mm2(Mm2EuType::NN, V, D, C, D, vc_bf0, cd_bf0, ds_f, TiuPrec::Fp32));
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, V, D, s_mat, s_mat, ds_f);
                }

                st.emit_dma_tensor(make_l2s_2d(V, D, D, DmaFormat::Fp32, s_mat, cfg.tag_rec_state, state_off));
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 5: Gate BEFORE RMSNorm + per-channel ssm_norm [H * V]:
    //   gated  = o * silu(g_out)
    //   out    = bf16(rmsnorm(gated, rms_eps) * ssm_norm[hh*V .. (hh+1)*V])
    // ------------------------------------------------------------------------
    {
        const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 128u);
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        const uint32_t f_sz = lmem_bytes(tm_cap, V, TiuPrec::Fp32);
        const uint32_t bf_sz = lmem_bytes(tm_cap, V, TiuPrec::Bf16);
        const uint32_t o_f = alloc(f_sz);
        const uint32_t g_bf = alloc(bf_sz);
        const uint32_t g_f = alloc(f_sz);
        const uint32_t t0 = alloc(f_sz), t1 = alloc(f_sz), t2 = alloc(f_sz), t3 = alloc(f_sz);
        const uint32_t red = alloc(lmem_bytes(tm_cap, 1u, TiuPrec::Fp32));
        const uint32_t nw0 = alloc(lmem_bytes(1u, V, TiuPrec::Fp32));
        const uint32_t nw_bc = alloc(lmem_bytes(kNpuNum, V, TiuPrec::Fp32));
        peak_lmem = std::max(peak_lmem, cur);

        const float inv_v = 1.0f / static_cast<float>(V);
        const uint32_t o_row_stride = use_wy ? (R * V) : V;
        const uint32_t o_step_off = use_wy ? ((R - 1u) * V) : 0u;
        const uint32_t o_head_rows = use_wy ? (cfg.M * R) : cfg.M;

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t hl = 0; hl < h_per_core; ++hl) {
                const uint32_t hh = c * h_per_core + hl;
                st.emit_dma_tensor(make_s2l_2d(1u, V, V, DmaFormat::Fp32, cfg.tag_ssm_norm,
                                               cfg.offset_ssm_norm + static_cast<uint64_t>(hh) * V * 4ULL, nw0));
                emit_lane_bcast(st, TiuPrec::Fp32, V, nw_bc, nw0);

                for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_cap) {
                    const uint32_t tm = std::min(tm_cap, cfg.M - m0);
                    const uint64_t o_off = cfg.offset_o_buf +
                                           (static_cast<uint64_t>(hh) * o_head_rows * V +
                                            static_cast<uint64_t>(m0) * o_row_stride + o_step_off) * 4ULL;
                    const uint64_t g_off = cfg.offset_g_out +
                                           (static_cast<uint64_t>(m0) * H * V + hh * V) * 2ULL;
                    const uint64_t out_off = cfg.offset_out +
                                             (static_cast<uint64_t>(m0) * H * V + hh * V) * 2ULL;

                    st.emit_dma_tensor(make_s2l_2d(tm, V, o_row_stride, DmaFormat::Fp32, cfg.tag_act, o_off, o_f));
                    st.emit_dma_tensor(make_s2l_2d(tm, V, H * V, DmaFormat::Bf16, tag_g_out, g_off, g_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, V, g_f, g_bf);

                    // silu(g_out)
                    emit_lmem_fp32_sigmoid(st, tm, V, g_f, t0, t0, t1, t2, t3);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, V, g_f, g_f, t0);
                    // gated = o * silu(g_out)
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, V, o_f, o_f, g_f);
                    // rmsnorm(gated, eps) * ssm_norm[hh]
                    emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, tm, V, red, o_f);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(inv_v));
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, red, red, f32_bits(cfg.rms_eps));
                    emit_rsqrt_fp32(st, tm, 1u, red, red);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, V, o_f, o_f, red);
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, V, o_f, o_f, nw_bc);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, V, g_bf, o_f);
                    st.emit_dma_tensor(make_l2s_2d(tm, V, H * V, DmaFormat::Bf16, g_bf, tag_out, out_off));
                }
            }
        }
    }

    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_gdp_core_4core: LMEM overflow (" + std::to_string(peak_lmem) + ")");
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 5. On-Chip Non-Gated Clamped ReLU^2 Sparse MoE (Decode + Prefill)
// ============================================================================

uint32_t emit_latent_moe_decode_onchip_4core(MultiCoreCmdBuffer& cmd_buf,
                                             const LatentMoeOnChipDecodeConfig& cfg,
                                             uint16_t& msg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t dim_align = num_cores * kNpuNum;
    if (cfg.top_k == 0 || cfg.top_k > cfg.n_experts || cfg.n_experts <= 1u ||
        cfg.group_size == 0 || cfg.latent_dim == 0 || cfg.ffn_exp_size == 0 ||
        (cfg.latent_dim % dim_align) != 0 || (cfg.ffn_exp_size % dim_align) != 0 ||
        !cfg.up_sliced.enabled() || !cfg.down_sliced.enabled()) {
        throw std::invalid_argument("LatentMoeOnChipDecodeConfig: invalid dimensions or unsliced weights");
    }

    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return m;
    };

    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }

    const uint32_t L = cfg.latent_dim;
    const uint32_t F = cfg.ffn_exp_size;
    const uint32_t K_top = cfg.top_k;
    uint32_t peak_lmem = 0;

    // ------------------------------------------------------------------------
    // Phase 1: Flattened Cross-Expert Zero-Bubble Up + Soft-Capped ReLU^2 via GDMA_gather
    // ------------------------------------------------------------------------
    {
        uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
        partition_cores(F, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
        const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);
        const uint32_t slice_n = cfg.up_sliced.slice_n;
        const uint32_t p0 = plane0_k_bytes(L, cfg.up_bits);
        const uint32_t p1 = plane1_k_bytes(L, cfg.up_bits);
        const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(cfg.up_bits, cfg.up_sym_zp);
        const uint32_t ng = L / cfg.group_size;

        auto calc_p1 = [&](uint32_t tn) -> uint32_t {
            uint32_t cur = 0;
            cur += lmem_bytes(1u, L, TiuPrec::Bf16);                 // x_addr
            cur += align64(K_top * kEuBytes);                        // idx_lmem
            cur += 2u * lmem_bytes(tn, p0, TiuPrec::Int8);           // w[2]
            if (p1 > 0) cur += 2u * lmem_bytes(tn, p1, TiuPrec::Int8);
            if (needs_u8q) cur += lmem_bytes(tn, L, TiuPrec::Int8);  // u8q
            cur += 2u * align64(div_up(tn, kNpuNum) * ng * 4u);      // q[2]
            const uint32_t dq_b = lmem_bytes(tn, L, TiuPrec::Bf16);
            const uint32_t act_one = align64(div_up(tn, kNpuNum) * kEuBytes);
            cur += std::max(dq_b, 5u * act_one);                     // dq aliased with 5 FP32 relu_sqr scratch
            cur += align64(div_up(tn, kNpuNum) * kEuBytes);          // yt_bf
            cur += 2u * align64(bf16_eu_stride(tn) * 2u);            // y_out[2]
            return cur;
        };

        uint32_t chosen_tn = 0;
        for (uint32_t cand : {512u, 384u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            if (cand > cfg.max_phase1_tn) continue;
            const uint32_t tn = std::min(cand, std::min(max_n, slice_n));
            if (tn == 0 || (tn % kNpuNum) != 0 || (slice_n % tn) != 0 || (max_n % tn) != 0) continue;
            if (calc_p1(tn) <= kLaneSize) { chosen_tn = tn; break; }
        }
        if (chosen_tn == 0) {
            throw std::runtime_error("emit_latent_moe_decode_onchip_4core: Phase 1 LMEM overflow");
        }

        uint32_t cur = 0;
        const uint32_t x_addr = cur;      cur += lmem_bytes(1u, L, TiuPrec::Bf16);
        const uint32_t idx_lmem = cur;    cur += align64(K_top * kEuBytes);
        const uint32_t w_one = lmem_bytes(chosen_tn, p0, TiuPrec::Int8);
        const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
        uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
        if (p1 > 0) {
            const uint32_t h1 = lmem_bytes(chosen_tn, p1, TiuPrec::Int8);
            whi_addr[0] = cur; cur += h1;
            whi_addr[1] = cur; cur += h1;
        }
        if (needs_u8q) {
            u8q_addr = cur; cur += lmem_bytes(chosen_tn, L, TiuPrec::Int8);
        }
        const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * ng * 4u);
        const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
        const uint32_t dq_b = lmem_bytes(chosen_tn, L, TiuPrec::Bf16);
        const uint32_t act_one = align64(div_up(chosen_tn, kNpuNum) * kEuBytes);
        const uint32_t dq_act = cur; cur += std::max(dq_b, 5u * act_one);
        const uint32_t yt_bf = cur;  cur += act_one;
        const uint32_t y_one = align64(bf16_eu_stride(chosen_tn) * 2u);
        const uint32_t y_out[2] = {cur, cur + y_one}; cur += 2u * y_one;
        peak_lmem = std::max(peak_lmem, cur);

        struct P1Job { uint32_t slot, n_abs, tn; };
        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t my_n = n_len[c];
            if (my_n == 0) continue;
            auto& st = cmd_buf.core(c);
            std::vector<P1Job> jobs;
            jobs.reserve(K_top * div_up(my_n, chosen_tn));
            for (uint32_t k = 0; k < K_top; ++k) {
                for (uint32_t ln = 0; ln < my_n; ln += chosen_tn) {
                    jobs.push_back({k, n_start[c] + ln, std::min(chosen_tn, my_n - ln)});
                }
            }

            st.emit_dma_tensor(make_s2l_2d(1u, L, L, DmaFormat::Bf16, cfg.tag_act, cfg.offset_latent_in, x_addr));
            st.emit_dma_tensor(make_s2l_2d(1u, K_top * 8u, K_top * 8u, DmaFormat::Int32,
                                           cfg.tag_act, cfg.offset_top_idx_eu, idx_lmem));

            auto load_w = [&](const P1Job& jb, uint32_t buf) {
                const uint32_t s_id = jb.n_abs / slice_n;
                const uint32_t ln_in = jb.n_abs % slice_n;
                const uint32_t cur_idx = idx_lmem + jb.slot * kEuBytes;
                const uint32_t lm_sn = cfg.up_sliced.lane_major ? slice_n : 0u;
                st.emit_dma_gather(make_s2l_gather_weight(
                    jb.tn, p0, cfg.up_sliced.w0_exp_stride, cfg.n_experts,
                    cfg.tag_up_weights, cfg.up_sliced.w0_base + static_cast<uint64_t>(s_id) * cfg.up_sliced.w0_slice_stride,
                    ln_in, cur_idx, w_addr[buf], lm_sn));
                if (p1 > 0) {
                    st.emit_dma_gather(make_s2l_gather_weight(
                        jb.tn, p1, cfg.up_sliced.w1_exp_stride, cfg.n_experts,
                        cfg.tag_up_weights, cfg.up_sliced.w1_base + static_cast<uint64_t>(s_id) * cfg.up_sliced.w1_slice_stride,
                        ln_in, cur_idx, whi_addr[buf], lm_sn));
                }
                st.emit_dma_gather(make_s2l_gather_scale(
                    jb.tn, ng, cfg.up_sliced.q_exp_stride, cfg.n_experts, cfg.up_sym_zp,
                    cfg.tag_up_weights, cfg.up_sliced.q_base + static_cast<uint64_t>(s_id) * cfg.up_sliced.q_slice_stride,
                    ln_in, cur_idx, q_addr[buf], lm_sn));
            };
            auto store_y = [&](const P1Job& jb, uint32_t buf) {
                st.emit_dma_tensor(make_l2s_2d(
                    1u, jb.tn, F, DmaFormat::Bf16, y_out[buf], cfg.tag_act,
                    cfg.offset_exp_act + (static_cast<uint64_t>(jb.slot) * F + jb.n_abs) * 2ULL));
            };

            load_w(jobs[0], 0u);
            for (size_t j = 0; j < jobs.size(); ++j) {
                const auto& jb = jobs[j];
                const uint32_t buf = static_cast<uint32_t>(j & 1u);
                st.parallel_begin();
                if (j + 1u < jobs.size()) load_w(jobs[j + 1u], static_cast<uint32_t>((j + 1u) & 1u));
                if (j > 0u) store_y(jobs[j - 1u], static_cast<uint32_t>((j - 1u) & 1u));

                emit_dequant_weight_tile_lhc(st, jb.tn, L, cfg.group_size, cfg.up_bits, false,
                                              w_addr[buf], whi_addr[buf], u8q_addr, q_addr[buf], dq_act, cfg.up_sym_zp);
                st.emit_mm2(make_mm2(Mm2EuType::NT, jb.tn, 1u, 1u, L, dq_act, x_addr, yt_bf, TiuPrec::Bf16));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, jb.tn, 1u, dq_act, yt_bf);
                emit_lmem_fp32_relu_sqr_to_bf16(st, jb.tn, 1u, cfg.relu_cap_limit, dq_act, yt_bf,
                                                dq_act + act_one, dq_act + 2u * act_one,
                                                dq_act + 3u * act_one, dq_act + 4u * act_one);
                emit_wc_ts_2d(st, TiuPrec::Bf16, 1u, jb.tn, y_out[buf], yt_bf);
                st.parallel_end();
            }
            store_y(jobs.back(), static_cast<uint32_t>((jobs.size() - 1u) & 1u));
        }
    }

    cmd_buf.emit_all_cores_barrier(next_msg());

    // ------------------------------------------------------------------------
    // Phase 2: Flattened Cross-Expert Zero-Bubble DownProj + FP32 Weighted Accum
    // ------------------------------------------------------------------------
    {
        uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
        partition_cores(L, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
        const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);
        const uint32_t slice_n = cfg.down_sliced.slice_n;
        const uint32_t p0 = plane0_k_bytes(F, cfg.down_bits);
        const uint32_t p1 = plane1_k_bytes(F, cfg.down_bits);
        const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(cfg.down_bits, cfg.down_sym_zp);
        const uint32_t ng = F / cfg.group_size;

        const uint32_t x_buf_cnt = cfg.flatten_phase2 ? 2u : 1u;
        auto calc_p2 = [&](uint32_t tn) -> uint32_t {
            uint32_t cur = 0;
            cur += lmem_bytes(max_n, 1u, TiuPrec::Fp32);           // acc_t_f32
            cur += lmem_bytes(max_n, 1u, TiuPrec::Bf16);           // out_t_bf
            cur += lmem_bytes(1u, max_n, TiuPrec::Bf16);           // out_row_bf
            cur += align64(K_top * kEuBytes);                      // idx_lmem
            cur += lmem_bytes(1u, K_top * 8u, TiuPrec::Fp32);      // ws_row
            cur += lmem_bytes(kNpuNum, K_top * 8u, TiuPrec::Fp32); // ws_bc
            cur += x_buf_cnt * lmem_bytes(1u, F, TiuPrec::Bf16);   // x_exp[1..2] [1, F]
            cur += 2u * lmem_bytes(tn, p0, TiuPrec::Int8);         // w[2]
            if (p1 > 0) cur += 2u * lmem_bytes(tn, p1, TiuPrec::Int8);
            if (needs_u8q) cur += lmem_bytes(tn, F, TiuPrec::Int8);
            cur += 2u * align64(div_up(tn, kNpuNum) * ng * 4u);    // q[2]
            cur += lmem_bytes(tn, F, TiuPrec::Bf16);               // dq
            cur += lmem_bytes(tn, 1u, TiuPrec::Bf16);              // yt_bf
            cur += lmem_bytes(tn, 1u, TiuPrec::Fp32);              // yt_f32
            return cur;
        };

        uint32_t chosen_tn = 0;
        for (uint32_t cand : {192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
            const uint32_t tn = std::min(cand, std::min(max_n, slice_n));
            if (tn == 0 || (tn % kNpuNum) != 0 || (slice_n % tn) != 0 || (max_n % tn) != 0) continue;
            if (calc_p2(tn) <= kLaneSize) { chosen_tn = tn; break; }
        }
        if (chosen_tn == 0) {
            throw std::runtime_error("emit_latent_moe_decode_onchip_4core: Phase 2 LMEM overflow");
        }

        uint32_t cur = 0;
        const uint32_t acc_t_f32 = cur;  cur += lmem_bytes(max_n, 1u, TiuPrec::Fp32);
        const uint32_t out_t_bf = cur;   cur += lmem_bytes(max_n, 1u, TiuPrec::Bf16);
        const uint32_t out_row_bf = cur; cur += lmem_bytes(1u, max_n, TiuPrec::Bf16);
        const uint32_t idx_lmem = cur;   cur += align64(K_top * kEuBytes);
        const uint32_t ws_row = cur;     cur += lmem_bytes(1u, K_top * 8u, TiuPrec::Fp32);
        const uint32_t ws_bc = cur;      cur += lmem_bytes(kNpuNum, K_top * 8u, TiuPrec::Fp32);
        const uint32_t x_one = lmem_bytes(1u, F, TiuPrec::Bf16);
        const uint32_t x_exp[2] = {cur, cfg.flatten_phase2 ? (cur + x_one) : cur};
        cur += x_buf_cnt * x_one;
        const uint32_t w_one = lmem_bytes(chosen_tn, p0, TiuPrec::Int8);
        const uint32_t w_lmem[2] = {cur, cur + w_one}; cur += 2u * w_one;
        uint32_t whi_lmem[2] = {0, 0}, u8q_lmem = 0;
        if (p1 > 0) {
            const uint32_t h1 = lmem_bytes(chosen_tn, p1, TiuPrec::Int8);
            whi_lmem[0] = cur; cur += h1;
            whi_lmem[1] = cur; cur += h1;
        }
        if (needs_u8q) {
            u8q_lmem = cur; cur += lmem_bytes(chosen_tn, F, TiuPrec::Int8);
        }
        const uint32_t q_one = align64(div_up(chosen_tn, kNpuNum) * ng * 4u);
        const uint32_t q_lmem[2] = {cur, cur + q_one}; cur += 2u * q_one;
        const uint32_t dq_lmem = cur; cur += lmem_bytes(chosen_tn, F, TiuPrec::Bf16);
        const uint32_t yt_bf = cur;   cur += lmem_bytes(chosen_tn, 1u, TiuPrec::Bf16);
        const uint32_t yt_f32 = cur;  cur += lmem_bytes(chosen_tn, 1u, TiuPrec::Fp32);
        peak_lmem = std::max(peak_lmem, cur);

        struct P2Job { uint32_t slot, ti; bool first_of_k; };
        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t my_n = n_len[c];
            if (my_n == 0) continue;
            auto& st = cmd_buf.core(c);

            st.emit_dma_tensor(make_s2l_2d(1u, K_top * 8u, K_top * 8u, DmaFormat::Int32,
                                           cfg.tag_act, cfg.offset_top_idx_eu, idx_lmem));
            st.emit_dma_tensor(make_s2l_2d(1u, K_top * 8u, K_top * 8u, DmaFormat::Fp32,
                                           cfg.tag_act, cfg.offset_top_w_eu, ws_row));
            emit_lane_bcast(st, TiuPrec::Fp32, K_top * 8u, ws_bc, ws_row);
            emit_ar_zero_f32(st, my_n, 1u, acc_t_f32);

            const uint32_t n_tiles = my_n / chosen_tn;
            auto load_dw = [&](uint32_t k, uint32_t ti, uint32_t buf) {
                const uint32_t n_abs = n_start[c] + ti * chosen_tn;
                const uint32_t s_id = n_abs / slice_n;
                const uint32_t ln_in = n_abs % slice_n;
                const uint32_t cur_idx = idx_lmem + k * kEuBytes;
                const uint32_t lm_sn = cfg.down_sliced.lane_major ? slice_n : 0u;
                st.emit_dma_gather(make_s2l_gather_weight(
                    chosen_tn, p0, cfg.down_sliced.w0_exp_stride, cfg.n_experts,
                    cfg.tag_down_weights,
                    cfg.down_sliced.w0_base + static_cast<uint64_t>(s_id) * cfg.down_sliced.w0_slice_stride,
                    ln_in, cur_idx, w_lmem[buf], lm_sn));
                if (p1 > 0) {
                    st.emit_dma_gather(make_s2l_gather_weight(
                        chosen_tn, p1, cfg.down_sliced.w1_exp_stride, cfg.n_experts,
                        cfg.tag_down_weights,
                        cfg.down_sliced.w1_base + static_cast<uint64_t>(s_id) * cfg.down_sliced.w1_slice_stride,
                        ln_in, cur_idx, whi_lmem[buf], lm_sn));
                }
                st.emit_dma_gather(make_s2l_gather_scale(
                    chosen_tn, ng, cfg.down_sliced.q_exp_stride, cfg.n_experts, cfg.down_sym_zp,
                    cfg.tag_down_weights,
                    cfg.down_sliced.q_base + static_cast<uint64_t>(s_id) * cfg.down_sliced.q_slice_stride,
                    ln_in, cur_idx, q_lmem[buf], lm_sn));
            };

            if (cfg.flatten_phase2) {
                // Continuous cross-expert zero-bubble ping-pong queue across all K_top * n_tiles jobs!
                std::vector<P2Job> jobs;
                jobs.reserve(K_top * n_tiles);
                for (uint32_t k = 0; k < K_top; ++k) {
                    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                        jobs.push_back({k, ti, ti == 0u});
                    }
                }
                auto load_x = [&](uint32_t k) {
                    st.emit_dma_tensor(make_s2l_2d(
                        1u, F, F, DmaFormat::Bf16, cfg.tag_act,
                        cfg.offset_exp_act + static_cast<uint64_t>(k) * F * 2ULL, x_exp[k & 1u]));
                };
                load_x(0u);
                load_dw(jobs[0].slot, jobs[0].ti, 0u);
                for (size_t j = 0; j < jobs.size(); ++j) {
                    const auto& jb = jobs[j];
                    const uint32_t buf = static_cast<uint32_t>(j & 1u);
                    const uint32_t xb = jb.slot & 1u;
                    const uint32_t local_n = jb.ti * chosen_tn;
                    const uint32_t cur_ws = ws_bc + jb.slot * kEuBytes;
                    st.parallel_begin();
                    if (j + 1u < jobs.size()) {
                        const auto& nxt = jobs[j + 1u];
                        load_dw(nxt.slot, nxt.ti, static_cast<uint32_t>((j + 1u) & 1u));
                        if (nxt.first_of_k) load_x(nxt.slot);
                    }
                    emit_dequant_weight_tile_lhc(st, chosen_tn, F, cfg.group_size, cfg.down_bits, false,
                                                  w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_lmem,
                                                  cfg.down_sym_zp);
                    st.emit_mm2(make_mm2(Mm2EuType::NT, chosen_tn, 1u, 1u, F, dq_lmem, x_exp[xb], yt_bf, TiuPrec::Bf16));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, chosen_tn, 1u, yt_f32, yt_bf);
                    emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, chosen_tn, 1u, yt_f32, yt_f32, cur_ws);
                    const uint32_t acc_sub = acc_t_f32 + (local_n / kNpuNum) * kEuBytes;
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, chosen_tn, 1u, acc_sub, acc_sub, yt_f32);
                    st.parallel_end();
                }
            } else {
                for (uint32_t k = 0; k < K_top; ++k) {
                    st.emit_dma_tensor(make_s2l_2d(
                        1u, F, F, DmaFormat::Bf16, cfg.tag_act,
                        cfg.offset_exp_act + static_cast<uint64_t>(k) * F * 2ULL, x_exp[0]));
                    const uint32_t cur_ws = ws_bc + k * kEuBytes;
                    load_dw(k, 0u, 0u);
                    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
                        const uint32_t buf = ti & 1u;
                        const uint32_t local_n = ti * chosen_tn;
                        st.parallel_begin();
                        if (ti + 1u < n_tiles) load_dw(k, ti + 1u, (ti + 1u) & 1u);
                        emit_dequant_weight_tile_lhc(st, chosen_tn, F, cfg.group_size, cfg.down_bits, false,
                                                      w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_lmem,
                                                      cfg.down_sym_zp);
                        st.emit_mm2(make_mm2(Mm2EuType::NT, chosen_tn, 1u, 1u, F, dq_lmem, x_exp[0], yt_bf, TiuPrec::Bf16));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, chosen_tn, 1u, yt_f32, yt_bf);
                        emit_ar_bcast_cw(st, ArEuType::Mul, TiuPrec::Fp32, chosen_tn, 1u, yt_f32, yt_f32, cur_ws);
                        const uint32_t acc_sub = acc_t_f32 + (local_n / kNpuNum) * kEuBytes;
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, chosen_tn, 1u, acc_sub, acc_sub, yt_f32);
                        st.parallel_end();
                    }
                }
            }

            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, my_n, 1u, out_t_bf, acc_t_f32);
            emit_wc_ts_2d(st, TiuPrec::Bf16, 1u, my_n, out_row_bf, out_t_bf);
            st.emit_dma_tensor(make_l2s_2d(1u, my_n, L, DmaFormat::Bf16, out_row_bf,
                                           cfg.tag_act, cfg.offset_latent_out + n_start[c] * 2ULL));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    return peak_lmem;
}

namespace {

constexpr uint32_t kLatentCbRows = 64u;

struct LatentCbBdcBlock {
    std::vector<uint8_t> bytes;
    std::vector<uint32_t> cmd_offs;
    size_t storage_bytes() const {
        return bytes.capacity() + sizeof(uint32_t) * cmd_offs.capacity();
    }
};

struct CbLatentUpReluKey {
    uint32_t L = 0, F = 0, gs = 0, bits = 0, tn = 0;
    uint16_t sym_zp = 0;
    uint32_t cap_bits = 0;
    uint32_t lm_slice = 0;
    bool operator==(const CbLatentUpReluKey& o) const {
        return L == o.L && F == o.F && gs == o.gs && bits == o.bits && tn == o.tn &&
               sym_zp == o.sym_zp && cap_bits == o.cap_bits && lm_slice == o.lm_slice;
    }
};
struct CbLatentUpReluKeyHash {
    size_t operator()(const CbLatentUpReluKey& k) const noexcept {
        uint64_t h = k.L * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.F); mix(k.gs); mix(k.bits); mix(k.tn);
        mix((static_cast<uint64_t>(k.sym_zp) << 32) | k.cap_bits);
        mix(k.lm_slice);
        return static_cast<size_t>(h);
    }
};

struct CbLatentUpReluMicroSet {
    uint32_t x_addr[2]{};
    uint32_t peak_lmem = 0;
    LatentCbBdcBlock bdc_up[kLatentCbRows][2][2]; // [tm-1][x_buf][w_buf]
    std::array<uint8_t, DmaTensorDesc::kSize> dma_x[kLatentCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_y[kLatentCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_w_p0[2]{}, dma_w_p1[2]{}, dma_q[2]{};
};

bool try_plan_latent_cb_up_lmem(uint32_t L, uint32_t F, uint32_t gs, uint32_t bits,
                                uint32_t num_cores, uint32_t slice_n, uint16_t sym_zp,
                                uint32_t& out_tn, uint32_t& out_peak) {
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(F, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);
    const uint32_t p0 = plane0_k_bytes(L, bits);
    const uint32_t p1 = plane1_k_bytes(L, bits);
    const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(bits, sym_zp);
    const uint32_t ng = L / gs;

    for (uint32_t cand : {512u, 384u, 256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
        const uint32_t tn = std::min(cand, max_n);
        if (tn == 0 || (tn % kNpuNum) != 0) continue;
        if (slice_n > 0 && (slice_n % tn) != 0) continue;
        bool all_div = true;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if ((n_len[c] % tn) != 0) { all_div = false; break; }
        }
        if (!all_div) continue;
        uint32_t cur = 0;
        cur += 2u * lmem_bytes(kLatentCbRows, L, TiuPrec::Bf16);
        cur += 2u * lmem_bytes(tn, p0, TiuPrec::Int8);
        if (p1 > 0) cur += 2u * lmem_bytes(tn, p1, TiuPrec::Int8);
        if (needs_u8q) cur += lmem_bytes(tn, L, TiuPrec::Int8);
        cur += 2u * align64(div_up(tn, kNpuNum) * ng * 4u);
        const uint32_t dq_b = lmem_bytes(tn, L, TiuPrec::Bf16);
        const uint32_t rf_b = lmem_bytes(tn, kLatentCbRows, TiuPrec::Fp32);
        cur += std::max(dq_b, 5u * rf_b);
        cur += lmem_bytes(tn, kLatentCbRows, TiuPrec::Bf16);
        cur += 2u * lmem_bytes(kLatentCbRows, tn, TiuPrec::Bf16);
        if (cur <= kLaneSize) {
            out_tn = tn;
            out_peak = cur;
            return true;
        }
    }
    return false;
}

std::shared_ptr<const CbLatentUpReluMicroSet> get_or_build_latent_cb_up_micro(const CbLatentUpReluKey& key) {
    static detail::BoundedCache<CbLatentUpReluKey, CbLatentUpReluMicroSet, CbLatentUpReluKeyHash> cache(32, 8u << 20);
    if (auto hit = cache.find(key)) return hit;
    auto ms = std::make_unique<CbLatentUpReluMicroSet>();
    const uint32_t L = key.L, F = key.F, gs = key.gs, bits = key.bits, tn = key.tn;
    const uint32_t ng = L / gs;
    const uint32_t p0 = plane0_k_bytes(L, bits);
    const uint32_t p1 = plane1_k_bytes(L, bits);
    const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(bits, key.sym_zp);
    float cap_limit = 0.0f;
    std::memcpy(&cap_limit, &key.cap_bits, sizeof(cap_limit));

    uint32_t cur = 0;
    const uint32_t x_one = lmem_bytes(kLatentCbRows, L, TiuPrec::Bf16);
    ms->x_addr[0] = cur; ms->x_addr[1] = cur + x_one; cur += 2u * x_one;
    const uint32_t w_one = lmem_bytes(tn, p0, TiuPrec::Int8);
    const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
    uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
    if (p1 > 0) {
        const uint32_t h1 = lmem_bytes(tn, p1, TiuPrec::Int8);
        whi_addr[0] = cur; cur += h1;
        whi_addr[1] = cur; cur += h1;
    }
    if (needs_u8q) {
        u8q_addr = cur; cur += lmem_bytes(tn, L, TiuPrec::Int8);
    }
    const uint32_t q_one = align64(div_up(tn, kNpuNum) * ng * 4u);
    const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
    const uint32_t dq_b = lmem_bytes(tn, L, TiuPrec::Bf16);
    const uint32_t rf_b = lmem_bytes(tn, kLatentCbRows, TiuPrec::Fp32);
    const uint32_t dq_act = cur; cur += std::max(dq_b, 5u * rf_b);
    const uint32_t yt_bf = cur;  cur += lmem_bytes(tn, kLatentCbRows, TiuPrec::Bf16);
    const uint32_t y_one = lmem_bytes(kLatentCbRows, tn, TiuPrec::Bf16);
    const uint32_t y_out[2] = {cur, cur + y_one}; cur += 2u * y_one;
    if (cur > kLaneSize) throw std::logic_error("latent_cb_up LMEM overflow");
    ms->peak_lmem = cur;

    for (uint32_t b = 0u; b < 2u; ++b) {
        ms->dma_w_p0[b] = (key.lm_slice
                               ? make_s2l_2d_lane_major(tn, key.lm_slice, p0, 0, 0, w_addr[b])
                               : make_s2l_2d(tn, p0, p0, DmaFormat::Int8, 0, 0, w_addr[b])).encode();
        if (p1 > 0) {
            ms->dma_w_p1[b] = (key.lm_slice
                                   ? make_s2l_2d_lane_major(tn, key.lm_slice, p1, 0, 0, whi_addr[b])
                                   : make_s2l_2d(tn, p1, p1, DmaFormat::Int8, 0, 0, whi_addr[b])).encode();
        }
        ms->dma_q[b] = (key.lm_slice
                            ? make_s2l_scale_zp_lane_major(tn, key.lm_slice, ng, 0, 0, q_addr[b], key.sym_zp)
                            : make_s2l_scale_zp_row_major(tn, ng, 0, 0, q_addr[b], key.sym_zp)).encode();
    }

    for (uint32_t tm = 1u; tm <= kLatentCbRows; ++tm) {
        for (uint32_t xb = 0u; xb < 2u; ++xb) {
            ms->dma_x[tm - 1u][xb] = make_s2l_2d(tm, L, L, DmaFormat::Bf16, 0, 0, ms->x_addr[xb]).encode();
            ms->dma_y[tm - 1u][xb] = make_l2s_2d(tm, tn, F, DmaFormat::Bf16, y_out[xb], 0, 0).encode();
            for (uint32_t wb = 0u; wb < 2u; ++wb) {
                CoreCmdStream cs(0);
                cs.set_record_cmd_offsets(true);
                emit_dequant_weight_tile_lhc(cs, tn, L, gs, bits, false,
                                              w_addr[wb], whi_addr[wb], u8q_addr, q_addr[wb], dq_act, key.sym_zp);
                cs.emit_mm2(make_mm2(Mm2EuType::NT, tn, tm, tm, L, dq_act, ms->x_addr[xb], yt_bf, TiuPrec::Bf16));
                emit_ar_cast(cs, TiuPrec::Fp32, TiuPrec::Bf16, tn, tm, dq_act, yt_bf);
                emit_lmem_fp32_relu_sqr_to_bf16(cs, tn, tm, cap_limit, dq_act, yt_bf,
                                                dq_act + rf_b, dq_act + 2u * rf_b,
                                                dq_act + 3u * rf_b, dq_act + 4u * rf_b);
                emit_wc_ts_2d(cs, TiuPrec::Bf16, tm, tn, y_out[wb], yt_bf);
                ms->bdc_up[tm - 1u][xb][wb].bytes = cs.bdc_bytes();
                ms->bdc_up[tm - 1u][xb][wb].cmd_offs = cs.bdc_cmd_offsets();
            }
        }
    }

    size_t bytes = sizeof(*ms);
    for (uint32_t m = 0; m < kLatentCbRows; ++m)
        for (uint32_t x = 0; x < 2u; ++x)
            for (uint32_t w = 0; w < 2u; ++w)
                bytes += ms->bdc_up[m][x][w].storage_bytes();
    return cache.insert(key, std::move(ms), bytes);
}

struct CbLatentDownKey {
    uint32_t F = 0, L = 0, gs = 0, bits = 0, tn = 0;
    uint16_t sym_zp = 0;
    uint32_t lm_slice = 0;
    bool operator==(const CbLatentDownKey& o) const {
        return F == o.F && L == o.L && gs == o.gs && bits == o.bits && tn == o.tn &&
               sym_zp == o.sym_zp && lm_slice == o.lm_slice;
    }
};
struct CbLatentDownKeyHash {
    size_t operator()(const CbLatentDownKey& k) const noexcept {
        uint64_t h = k.F * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); };
        mix(k.L); mix(k.gs); mix(k.bits); mix(k.tn); mix(k.sym_zp); mix(k.lm_slice);
        return static_cast<size_t>(h);
    }
};

struct CbLatentDownMicroSet {
    uint32_t peak_lmem = 0;
    LatentCbBdcBlock bdc_dn[kLatentCbRows][2][2]; // [tm-1][x_buf][w_buf]
    std::array<uint8_t, DmaTensorDesc::kSize> dma_x[kLatentCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_y[kLatentCbRows][2]{};
    std::array<uint8_t, DmaTensorDesc::kSize> dma_w_p0[2]{}, dma_w_p1[2]{}, dma_q[2]{};
};

bool try_plan_latent_cb_down_lmem(uint32_t F, uint32_t L, uint32_t gs, uint32_t bits,
                                  uint32_t num_cores, uint32_t slice_n, uint16_t sym_zp,
                                  uint32_t& out_tn, uint32_t& out_peak) {
    uint32_t n_start[kCoreNum] = {0}, n_len[kCoreNum] = {0};
    partition_cores(L, num_cores, n_start, n_len, /*prefer_multiple_16=*/true);
    const uint32_t max_n = *std::max_element(n_len, n_len + num_cores);
    const uint32_t p0 = plane0_k_bytes(F, bits);
    const uint32_t p1 = plane1_k_bytes(F, bits);
    const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(bits, sym_zp);
    const uint32_t ng = F / gs;

    for (uint32_t cand : {256u, 192u, 128u, 96u, 64u, 48u, 32u, 16u}) {
        const uint32_t tn = std::min(cand, max_n);
        if (tn == 0 || (tn % kNpuNum) != 0) continue;
        if (slice_n > 0 && (slice_n % tn) != 0) continue;
        bool all_div = true;
        for (uint32_t c = 0; c < num_cores; ++c) {
            if ((n_len[c] % tn) != 0) { all_div = false; break; }
        }
        if (!all_div) continue;
        uint32_t cur = 0;
        cur += 2u * lmem_bytes(kLatentCbRows, F, TiuPrec::Bf16);
        cur += 2u * lmem_bytes(tn, p0, TiuPrec::Int8);
        if (p1 > 0) cur += 2u * lmem_bytes(tn, p1, TiuPrec::Int8);
        if (needs_u8q) cur += lmem_bytes(tn, F, TiuPrec::Int8);
        cur += 2u * align64(div_up(tn, kNpuNum) * ng * 4u);
        cur += lmem_bytes(tn, F, TiuPrec::Bf16);
        cur += lmem_bytes(tn, kLatentCbRows, TiuPrec::Bf16);
        cur += 2u * lmem_bytes(kLatentCbRows, tn, TiuPrec::Bf16);
        if (cur <= kLaneSize) {
            out_tn = tn;
            out_peak = cur;
            return true;
        }
    }
    return false;
}

std::shared_ptr<const CbLatentDownMicroSet> get_or_build_latent_cb_down_micro(const CbLatentDownKey& key) {
    static detail::BoundedCache<CbLatentDownKey, CbLatentDownMicroSet, CbLatentDownKeyHash> cache(32, 8u << 20);
    if (auto hit = cache.find(key)) return hit;
    auto ms = std::make_unique<CbLatentDownMicroSet>();
    const uint32_t F = key.F, L = key.L, gs = key.gs, bits = key.bits, tn = key.tn;
    const uint32_t ng = F / gs;
    const uint32_t p0 = plane0_k_bytes(F, bits);
    const uint32_t p1 = plane1_k_bytes(F, bits);
    const bool needs_u8q = (p1 > 0u) || is_mxfp4_weight(bits, key.sym_zp);

    uint32_t cur = 0;
    const uint32_t x_one = lmem_bytes(kLatentCbRows, F, TiuPrec::Bf16);
    const uint32_t x_addr[2] = {cur, cur + x_one}; cur += 2u * x_one;
    const uint32_t w_one = lmem_bytes(tn, p0, TiuPrec::Int8);
    const uint32_t w_addr[2] = {cur, cur + w_one}; cur += 2u * w_one;
    uint32_t whi_addr[2] = {0, 0}, u8q_addr = 0;
    if (p1 > 0) {
        const uint32_t h1 = lmem_bytes(tn, p1, TiuPrec::Int8);
        whi_addr[0] = cur; cur += h1;
        whi_addr[1] = cur; cur += h1;
    }
    if (needs_u8q) {
        u8q_addr = cur; cur += lmem_bytes(tn, F, TiuPrec::Int8);
    }
    const uint32_t q_one = align64(div_up(tn, kNpuNum) * ng * 4u);
    const uint32_t q_addr[2] = {cur, cur + q_one}; cur += 2u * q_one;
    const uint32_t dq_addr = cur; cur += lmem_bytes(tn, F, TiuPrec::Bf16);
    const uint32_t yt_addr = cur; cur += lmem_bytes(tn, kLatentCbRows, TiuPrec::Bf16);
    const uint32_t y_one = lmem_bytes(kLatentCbRows, tn, TiuPrec::Bf16);
    const uint32_t y_out[2] = {cur, cur + y_one}; cur += 2u * y_one;
    if (cur > kLaneSize) throw std::logic_error("latent_cb_down LMEM overflow");
    ms->peak_lmem = cur;

    for (uint32_t b = 0u; b < 2u; ++b) {
        ms->dma_w_p0[b] = (key.lm_slice
                               ? make_s2l_2d_lane_major(tn, key.lm_slice, p0, 0, 0, w_addr[b])
                               : make_s2l_2d(tn, p0, p0, DmaFormat::Int8, 0, 0, w_addr[b])).encode();
        if (p1 > 0) {
            ms->dma_w_p1[b] = (key.lm_slice
                                   ? make_s2l_2d_lane_major(tn, key.lm_slice, p1, 0, 0, whi_addr[b])
                                   : make_s2l_2d(tn, p1, p1, DmaFormat::Int8, 0, 0, whi_addr[b])).encode();
        }
        ms->dma_q[b] = (key.lm_slice
                            ? make_s2l_scale_zp_lane_major(tn, key.lm_slice, ng, 0, 0, q_addr[b], key.sym_zp)
                            : make_s2l_scale_zp_row_major(tn, ng, 0, 0, q_addr[b], key.sym_zp)).encode();
    }

    for (uint32_t tm = 1u; tm <= kLatentCbRows; ++tm) {
        for (uint32_t xb = 0u; xb < 2u; ++xb) {
            ms->dma_x[tm - 1u][xb] = make_s2l_2d(tm, F, F, DmaFormat::Bf16, 0, 0, x_addr[xb]).encode();
            ms->dma_y[tm - 1u][xb] = make_l2s_2d(tm, tn, L, DmaFormat::Bf16, y_out[xb], 0, 0).encode();
            for (uint32_t wb = 0u; wb < 2u; ++wb) {
                CoreCmdStream cs(0);
                cs.set_record_cmd_offsets(true);
                emit_dequant_weight_tile_lhc(cs, tn, F, gs, bits, false,
                                              w_addr[wb], whi_addr[wb], u8q_addr, q_addr[wb], dq_addr, key.sym_zp);
                cs.emit_mm2(make_mm2(Mm2EuType::NT, tn, tm, tm, F, dq_addr, x_addr[xb], yt_addr, TiuPrec::Bf16));
                emit_wc_ts_2d(cs, TiuPrec::Bf16, tm, tn, y_out[wb], yt_addr);
                ms->bdc_dn[tm - 1u][xb][wb].bytes = cs.bdc_bytes();
                ms->bdc_dn[tm - 1u][xb][wb].cmd_offs = cs.bdc_cmd_offsets();
            }
        }
    }

    size_t bytes = sizeof(*ms);
    for (uint32_t m = 0; m < kLatentCbRows; ++m)
        for (uint32_t x = 0; x < 2u; ++x)
            for (uint32_t w = 0; w < 2u; ++w)
                bytes += ms->bdc_dn[m][x][w].storage_bytes();
    return cache.insert(key, std::move(ms), bytes);
}

std::vector<MoeExpertBucket> split_latent_cb_buckets(const MoeRouteResult& route,
                                                     size_t b_beg, size_t b_end) {
    std::vector<MoeExpertBucket> out;
    out.reserve(b_end - b_beg);
    for (size_t bi = b_beg; bi < b_end; ++bi) {
        const auto& bk = route.buckets[bi];
        for (uint32_t off = 0; off < bk.count; off += kLatentCbRows) {
            const uint32_t cnt = std::min(kLatentCbRows, bk.count - off);
            out.push_back(MoeExpertBucket{bk.expert_id, bk.row_offset + off, cnt});
        }
    }
    return out;
}

} // namespace

void estimate_latent_moe_prefill_bytes(const LatentMoePrefillConfig& cfg,
                                       const MoeRouteResult& route,
                                       std::array<size_t, kCoreNum>& out_bdc_cap,
                                       std::array<size_t, kCoreNum>& out_gdma_cap,
                                       uint32_t num_cores) {
    out_bdc_cap.fill(0u);
    out_gdma_cap.fill(0u);
    const size_t b_beg = std::min(cfg.bucket_begin, route.buckets.size());
    const size_t b_end = std::min(cfg.bucket_end, route.buckets.size());
    size_t n_sub_bks = 0;
    for (size_t bi = b_beg; bi < b_end; ++bi) {
        n_sub_bks += div_up(route.buckets[bi].count, kLatentCbRows);
    }

    uint32_t up_tn = 64u, up_pk = 0, dn_tn = 64u, dn_pk = 0;
    try_plan_latent_cb_up_lmem(cfg.latent_dim, cfg.ffn_exp_size, cfg.group_size, cfg.up_bits,
                               num_cores, cfg.up_sliced.slice_n, cfg.up_sym_zp, up_tn, up_pk);
    try_plan_latent_cb_down_lmem(cfg.ffn_exp_size, cfg.latent_dim, cfg.group_size, cfg.down_bits,
                                 num_cores, cfg.down_sliced.slice_n, cfg.down_sym_zp, dn_tn, dn_pk);

    const size_t up_tiles = div_up(div_up(cfg.ffn_exp_size, num_cores), std::max<uint32_t>(16u, up_tn));
    const size_t dn_tiles = div_up(div_up(cfg.latent_dim, num_cores), std::max<uint32_t>(16u, dn_tn));
    const size_t P = static_cast<size_t>(cfg.M) * route.top_k;
    const size_t p_per = div_up(static_cast<uint32_t>(P), num_cores);
    const size_t m_per = div_up(cfg.M, num_cores);

    for (uint32_t c = 0; c < num_cores; ++c) {
        size_t eb = 16384u;
        size_t eg = 16384u;
        if (cfg.emit_stage1_gather && !cfg.direct_gather) {
            eg += p_per * 192u + 4096u;
        }
        eb += n_sub_bks * (up_tiles * 3600u + dn_tiles * 2200u);
        eg += n_sub_bks * (up_tiles * 512u + dn_tiles * 512u + 512u);
        if (cfg.emit_stage3_scatter) {
            eb += m_per * (route.top_k * 4u + 8u) * 64u + 16384u;
            eg += m_per * (route.top_k + 4u) * 96u + 16384u;
        }
        out_bdc_cap[c] = align_up_sz(eb + 32768u, 4096u);
        out_gdma_cap[c] = align_up_sz(eg + 32768u, 4096u);
    }
}

uint32_t emit_latent_moe_prefill_4core(
    MultiCoreCmdBuffer& cmd_buf,
    const LatentMoePrefillConfig& cfg,
    const MoeRouteResult& route,
    uint16_t& msg,
    bool finalize_in_workers,
    const std::function<void(uint32_t, size_t, size_t)>& on_core_finalized) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t dim_align = num_cores * kNpuNum;
    if (cfg.M == 0 || cfg.latent_dim == 0 || cfg.ffn_exp_size == 0 ||
        (cfg.latent_dim % dim_align) != 0 || (cfg.ffn_exp_size % dim_align) != 0 ||
        !cfg.up_sliced.enabled() || !cfg.down_sliced.enabled()) {
        throw std::invalid_argument("LatentMoePrefillConfig: invalid dimensions or unsliced weights");
    }

    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18u + ((msg - 0x18u + 1u) & 0x3Fu));
        return m;
    };

    const uint32_t L = cfg.latent_dim;
    const uint32_t F = cfg.ffn_exp_size;
    const uint32_t K_top = route.top_k;
    const uint32_t P = cfg.M * K_top;
    const size_t b_beg = std::min(cfg.bucket_begin, route.buckets.size());
    const size_t b_end = std::min(cfg.bucket_end, route.buckets.size());

    // ------------------------------------------------------------------------
    // High-Throughput Fast Path: LMEM-Fused Cross-Bucket Zero-Bubble Up+ReluSqr & Down,
    // Direct GDMA_gather Input, 64-Lane Batched Scatter-Reduce, 4-Thread Parallel Emit!
    // ------------------------------------------------------------------------
    uint32_t cb_up_tn = 0, cb_up_pk = 0, cb_dn_tn = 0, cb_dn_pk = 0;
    const bool use_fast = cfg.cross_bucket_zero_bubble &&
                          try_plan_latent_cb_up_lmem(L, F, cfg.group_size, cfg.up_bits, num_cores,
                                                     cfg.up_sliced.slice_n, cfg.up_sym_zp, cb_up_tn, cb_up_pk) &&
                          try_plan_latent_cb_down_lmem(F, L, cfg.group_size, cfg.down_bits, num_cores,
                                                       cfg.down_sliced.slice_n, cfg.down_sym_zp, cb_dn_tn, cb_dn_pk);

    if (use_fast) {
        const auto sub_bks = split_latent_cb_buckets(route, b_beg, b_end);
        const uint32_t up_lm_s = cfg.up_sliced.lane_major ? cfg.up_sliced.slice_n : 0u;
        const uint32_t dn_lm_s = cfg.down_sliced.lane_major ? cfg.down_sliced.slice_n : 0u;
        std::shared_ptr<const CbLatentUpReluMicroSet> up_ms = nullptr;
        std::shared_ptr<const CbLatentDownMicroSet> dn_ms = nullptr;
        uint32_t peak_lmem = 0;
        if (!sub_bks.empty()) {
            const CbLatentUpReluKey uk{L, F, cfg.group_size, cfg.up_bits, cb_up_tn,
                                       cfg.up_sym_zp, f32_bits(cfg.relu_cap_limit), up_lm_s};
            const CbLatentDownKey dk{F, L, cfg.group_size, cfg.down_bits, cb_dn_tn,
                                     cfg.down_sym_zp, dn_lm_s};
            up_ms = get_or_build_latent_cb_up_micro(uk);
            dn_ms = get_or_build_latent_cb_down_micro(dk);
            peak_lmem = std::max(peak_lmem, std::max(up_ms->peak_lmem, dn_ms->peak_lmem));
        }

        const bool stage1_needed = cfg.emit_stage1_gather && !cfg.direct_gather;
        const uint16_t msg_after_gather = stage1_needed ? next_msg() : 0u;
        const uint16_t msg_after_up = !sub_bks.empty() ? next_msg() : 0u;
        const uint16_t msg_after_down = cfg.emit_stage3_scatter ? next_msg() : 0u;
        const uint16_t msg_end = cfg.emit_end_barrier ? next_msg() : 0u;
        const uint8_t total_engines = cmd_buf.total_engines();

        uint32_t up_start[kCoreNum] = {0}, up_len[kCoreNum] = {0};
        uint32_t dn_start[kCoreNum] = {0}, dn_len[kCoreNum] = {0};
        uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
        uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
        partition_cores(F, num_cores, up_start, up_len, /*prefer_multiple_16=*/true);
        partition_cores(L, num_cores, dn_start, dn_len, /*prefer_multiple_16=*/true);
        partition_cores(P, num_cores, p_start, p_len, false);
        partition_cores(cfg.M, num_cores, m_start, m_len, false);

        // Pre-encode Batched 64-lane Scatter-Reduce descriptors if enabled
        const uint32_t w_lane = L / kNpuNum;
        const uint32_t w_lane_bf_eu = bf16_eu_stride(w_lane);
        const uint32_t w_lane_bf_bytes = w_lane_bf_eu * 2u;
        const uint32_t w_lane_f32_eu = f32_eu_stride(w_lane);
        const uint32_t w_lane_f32_bytes = w_lane_f32_eu * 4u;

        uint32_t s3_nb = 0;
        if (cfg.emit_stage3_scatter && cfg.vectorize_scatter_64lane &&
            cfg.offset_routing_w_t != UINT64_MAX && cfg.M >= 4u) {
            const uint32_t max_core_m = *std::max_element(m_len, m_len + num_cores);
            for (uint32_t cand : {64u, 32u, 16u, 8u, 4u}) {
                const uint32_t nb = std::min(cand, max_core_m);
                if (nb < 4u) continue;
                const uint32_t est = 2u * align64(nb * w_lane_f32_bytes) +
                                     4u * align64(nb * w_lane_bf_bytes) +
                                     4u * align64(f32_eu_stride(nb) * 4u) + 512u;
                if (est <= kLaneSize) { s3_nb = nb; break; }
            }
        }
        const bool use_batched_s3 = (s3_nb >= 4u);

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

        struct BatchedS3Raw {
            uint32_t nb = 0;
            uint32_t v_tmpbf[2] = {0, 0};
            std::array<uint8_t, DmaTensorDesc::kSize> s2l_row[2]{};
            std::array<uint8_t, DmaTensorDesc::kSize> l2s_out[2]{};
            std::array<uint8_t, DmaTensorDesc::kSize> s2l_w[2]{};
            std::array<uint8_t, CwBcDesc::kSize> lbc_w[2]{};
            std::array<uint8_t, ArDesc::kSize> zero_acc{};
            std::array<uint8_t, ArDesc::kSize> cast_bf_to_tmp[2]{};
            std::array<uint8_t, ArDesc::kSize> mul_tmp_w[2]{};
            std::array<uint8_t, ArDesc::kSize> add_acc_tmp{};
            std::array<uint8_t, ArDesc::kSize> cast_acc_to_out[2]{};
        };
        auto build_bs3 = [&](uint32_t nb, uint32_t& out_pk) -> BatchedS3Raw {
            BatchedS3Raw r;
            r.nb = nb;
            uint32_t sc = 0;
            // Fixed allocations using s3_nb so full tile and tail tile never alias!
            const uint32_t v_acc = sc;  sc += align64(s3_nb * w_lane_f32_bytes);
            const uint32_t v_tmpf = sc; sc += align64(s3_nb * w_lane_f32_bytes);
            const uint32_t bf_sz = align64(s3_nb * w_lane_bf_bytes);
            r.v_tmpbf[0] = sc; sc += bf_sz;
            r.v_tmpbf[1] = sc; sc += bf_sz;
            const uint32_t v_outbf[2] = {sc, sc + bf_sz}; sc += 2u * bf_sz;
            const uint32_t w_sz = align64(f32_eu_stride(s3_nb) * 4u);
            const uint32_t v_w0[2] = {sc, sc + w_sz}; sc += 2u * w_sz;
            const uint32_t v_wbc[2] = {sc, sc + w_sz}; sc += 2u * w_sz;
            out_pk = std::max(out_pk, sc);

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
                r.l2s_out[b] = make_l2s_3d_16lane(nb, w_lane, DmaFormat::Bf16, v_outbf[b], cfg.tag_act, 0u).encode();
                r.s2l_w[b] = make_s2l_2d(1u, nb, cfg.M, DmaFormat::Fp32, cfg.tag_routing, 0u, v_w0[b]).encode();
                r.lbc_w[b] = cap_bc([&](CoreCmdStream& cs) {
                    emit_lane_bcast(cs, TiuPrec::Fp32, nb, v_wbc[b], v_w0[b]);
                });
                r.cast_bf_to_tmp[b] = emit_ar_n(ArEuType::Cast, TiuPrec::Fp32, TiuPrec::Bf16, 1, v_tmpf, r.v_tmpbf[b], 0, false);
                r.mul_tmp_w[b] = emit_ar_n(ArEuType::Mul, TiuPrec::Fp32, TiuPrec::Fp32, 2, v_tmpf, v_tmpf, v_wbc[b], true);
                r.cast_acc_to_out[b] = emit_ar_n(ArEuType::Cast, TiuPrec::Bf16, TiuPrec::Fp32, 1, v_outbf[b], v_acc, 0, false);
            }
            r.zero_acc = cap_ar([&](CoreCmdStream& cs) {
                ArDesc a;
                a.tsk_eu_typ = ArEuType::Copy;
                a.tsk_opd_num = 1;
                a.opt_opd0_const = 1;
                a.opt_res0_prec = TiuPrec::Fp32;
                a.opt_opd0_prec = TiuPrec::Fp32;
                a.res0_n = static_cast<uint16_t>(nb);
                a.res0_c = static_cast<uint16_t>(kNpuNum);
                a.res0_w = static_cast<uint16_t>(w_lane);
                a.res0_addr = v_acc;
                a.opd0_addr = 0u;
                cs.emit_ar(a);
            });
            r.add_acc_tmp = emit_ar_n(ArEuType::Add, TiuPrec::Fp32, TiuPrec::Fp32, 2, v_acc, v_acc, v_tmpf, false);
            return r;
        };

        BatchedS3Raw bs3_full;
        std::array<BatchedS3Raw, kCoreNum> bs3_tail;
        if (use_batched_s3) {
            bs3_full = build_bs3(s3_nb, peak_lmem);
            for (uint32_t c = 0; c < num_cores; ++c) {
                const uint32_t rem = m_len[c] % s3_nb;
                if (rem > 0u) bs3_tail[c] = build_bs3(rem, peak_lmem);
            }
        }

        const uint32_t up_p0 = plane0_k_bytes(L, cfg.up_bits);
        const uint32_t up_p1 = plane1_k_bytes(L, cfg.up_bits);
        const uint32_t up_ng = L / cfg.group_size;
        const uint64_t up_q_eb = (cfg.up_sym_zp != 0u) ? 2ULL : 4ULL;
        const uint32_t dn_p0 = plane0_k_bytes(F, cfg.down_bits);
        const uint32_t dn_p1 = plane1_k_bytes(F, cfg.down_bits);
        const uint32_t dn_ng = F / cfg.group_size;
        const uint64_t dn_q_eb = (cfg.down_sym_zp != 0u) ? 2ULL : 4ULL;

        auto assemble_core = [&](uint32_t c) {
            auto& st = cmd_buf.core(c);
            auto emit_core_barrier = [&](uint16_t raw_msg) {
                if (num_cores > 1u) {
                    st.emit_msg_sync(cmd_buf.map_msg_id(raw_msg), total_engines);
                }
            };

            std::array<uint8_t, DmaTensorDesc::kSize> dma_tmp{};

            // Stage 1: Hardware DDR-to-DDR GDMA_gather (only when !direct_gather)
            if (stage1_needed) {
                const uint32_t pb = p_start[c];
                const uint32_t pl = p_len[c];
                if (pl > 0u) {
                    DmaGatherDesc d;
                    d.src_data_format = DmaFormat::Bf16;
                    d.src_hstride = d.dst_hstride = d.src_wsize = d.dst_wsize = static_cast<uint16_t>(L);
                    d.src_hsize = cfg.M;
                    d.dst_hsize = d.index_hsize = pl;
                    d.src_cstride = L * cfg.M;
                    d.dst_cstride = L * pl;
                    d.index_cstride = pl;
                    d.src_addr = make_tagged_addr(cfg.tag_act, cfg.offset_latent_in);
                    d.dst_addr = make_tagged_addr(cfg.tag_act, cfg.offset_packed_in + static_cast<uint64_t>(pb) * L * 2ULL);
                    d.index_addr = make_tagged_addr(cfg.tag_routing, cfg.offset_gather_tok + static_cast<uint64_t>(pb) * 4ULL);
                    st.emit_dma_gather(d);
                }
                emit_core_barrier(msg_after_gather);
            }

            // Stage 2a: Cross-Bucket Zero-Bubble LMEM-Fused UpProj + Soft-Capped ReLU^2!
            if (!sub_bks.empty() && up_len[c] > 0u) {
                struct Job { uint32_t bk_idx, n_abs; bool first_of_bk; };
                const uint32_t my_n = up_len[c];
                const uint32_t n_base = up_start[c];
                std::vector<Job> jobs;
                jobs.reserve(sub_bks.size() * (my_n / cb_up_tn));
                for (uint32_t bi = 0; bi < sub_bks.size(); ++bi) {
                    for (uint32_t ln = 0; ln < my_n; ln += cb_up_tn) {
                        jobs.push_back({bi, n_base + ln, ln == 0u});
                    }
                }
                auto load_x = [&](uint32_t bi) {
                    const auto& bk = sub_bks[bi];
                    if (cfg.direct_gather) {
                        DmaGatherDesc d = detail::indexed_bf16_rows(
                            bk.count, L, cfg.M, cfg.tag_act, cfg.offset_latent_in,
                            cfg.offset_gather_tok + static_cast<uint64_t>(bk.row_offset) * 4ULL,
                            up_ms->x_addr[bi & 1u]);
                        d.index_addr = make_tagged_addr(
                            cfg.tag_routing, cfg.offset_gather_tok + static_cast<uint64_t>(bk.row_offset) * 4ULL);
                        st.emit_dma_gather(d);
                        return;
                    }
                    dma_tmp = up_ms->dma_x[bk.count - 1u][bi & 1u];
                    patch_dma_addr64(dma_tmp.data(), false,
                                     make_tagged_addr(cfg.tag_act,
                                                      cfg.offset_packed_in + static_cast<uint64_t>(bk.row_offset) * L * 2ULL));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                };
                auto load_w = [&](const Job& jb, uint32_t buf) {
                    const uint64_t e = sub_bks[jb.bk_idx].expert_id;
                    const auto& sl = cfg.up_sliced;
                    const uint32_t s_id = jb.n_abs / sl.slice_n;
                    const uint32_t ln_in = jb.n_abs % sl.slice_n;
                    const uint64_t row_off = sl.lane_major ? static_cast<uint64_t>(ln_in / kNpuNum)
                                                           : static_cast<uint64_t>(ln_in);
                    const uint64_t w0_off = sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride +
                                            e * sl.w0_exp_stride + row_off * up_p0;
                    const uint64_t q_off = sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride +
                                           e * sl.q_exp_stride + row_off * up_ng * up_q_eb;
                    dma_tmp = up_ms->dma_w_p0[buf];
                    patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_up_weights, w0_off));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    if (up_p1 > 0) {
                        const uint64_t w1_off = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                                                e * sl.w1_exp_stride + row_off * up_p1;
                        dma_tmp = up_ms->dma_w_p1[buf];
                        patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_up_weights, w1_off));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    }
                    dma_tmp = up_ms->dma_q[buf];
                    patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_up_weights, q_off));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                };
                auto store_y = [&](const Job& jb, uint32_t buf) {
                    const auto& bk = sub_bks[jb.bk_idx];
                    dma_tmp = up_ms->dma_y[bk.count - 1u][buf];
                    patch_dma_addr64(dma_tmp.data(), true,
                                     make_tagged_addr(cfg.tag_act,
                                                      cfg.offset_packed_act +
                                                          (static_cast<uint64_t>(bk.row_offset - cfg.act_row_base) * F +
                                                           jb.n_abs) * 2ULL));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                };

                load_x(0u);
                load_w(jobs[0], 0u);
                for (size_t j = 0; j < jobs.size(); ++j) {
                    const auto& jb = jobs[j];
                    const uint32_t tm_idx = sub_bks[jb.bk_idx].count - 1u;
                    const uint32_t xb = jb.bk_idx & 1u;
                    const uint32_t buf = static_cast<uint32_t>(j & 1u);
                    st.parallel_begin();
                    if (j + 1u < jobs.size()) {
                        load_w(jobs[j + 1u], static_cast<uint32_t>((j + 1u) & 1u));
                        if (jobs[j + 1u].first_of_bk) load_x(jobs[j + 1u].bk_idx);
                    }
                    if (j > 0u) store_y(jobs[j - 1u], static_cast<uint32_t>((j - 1u) & 1u));
                    const auto& blk = up_ms->bdc_up[tm_idx][xb][buf];
                    st.emit_raw_bdc_block_dep(blk.bytes.data(), blk.bytes.size(), blk.cmd_offs);
                    st.parallel_end();
                }
                store_y(jobs.back(), static_cast<uint32_t>((jobs.size() - 1u) & 1u));
            }
            if (!sub_bks.empty()) {
                emit_core_barrier(msg_after_up);
            }

            // Stage 2b: Cross-Bucket Zero-Bubble DownProj!
            if (!sub_bks.empty() && dn_len[c] > 0u) {
                struct Job { uint32_t bk_idx, n_abs; bool first_of_bk; };
                const uint32_t my_n = dn_len[c];
                const uint32_t n_base = dn_start[c];
                std::vector<Job> jobs;
                jobs.reserve(sub_bks.size() * (my_n / cb_dn_tn));
                for (uint32_t bi = 0; bi < sub_bks.size(); ++bi) {
                    for (uint32_t ln = 0; ln < my_n; ln += cb_dn_tn) {
                        jobs.push_back({bi, n_base + ln, ln == 0u});
                    }
                }
                auto load_x = [&](uint32_t bi) {
                    const auto& bk = sub_bks[bi];
                    dma_tmp = dn_ms->dma_x[bk.count - 1u][bi & 1u];
                    patch_dma_addr64(dma_tmp.data(), false,
                                     make_tagged_addr(cfg.tag_act,
                                                      cfg.offset_packed_act +
                                                          static_cast<uint64_t>(bk.row_offset - cfg.act_row_base) * F * 2ULL));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                };
                auto load_w = [&](const Job& jb, uint32_t buf) {
                    const uint64_t e = sub_bks[jb.bk_idx].expert_id;
                    const auto& sl = cfg.down_sliced;
                    const uint32_t s_id = jb.n_abs / sl.slice_n;
                    const uint32_t ln_in = jb.n_abs % sl.slice_n;
                    const uint64_t row_off = sl.lane_major ? static_cast<uint64_t>(ln_in / kNpuNum)
                                                           : static_cast<uint64_t>(ln_in);
                    const uint64_t w0_off = sl.w0_base + static_cast<uint64_t>(s_id) * sl.w0_slice_stride +
                                            e * sl.w0_exp_stride + row_off * dn_p0;
                    const uint64_t q_off = sl.q_base + static_cast<uint64_t>(s_id) * sl.q_slice_stride +
                                           e * sl.q_exp_stride + row_off * dn_ng * dn_q_eb;
                    dma_tmp = dn_ms->dma_w_p0[buf];
                    patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_down_weights, w0_off));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    if (dn_p1 > 0) {
                        const uint64_t w1_off = sl.w1_base + static_cast<uint64_t>(s_id) * sl.w1_slice_stride +
                                                e * sl.w1_exp_stride + row_off * dn_p1;
                        dma_tmp = dn_ms->dma_w_p1[buf];
                        patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_down_weights, w1_off));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    }
                    dma_tmp = dn_ms->dma_q[buf];
                    patch_dma_addr64(dma_tmp.data(), false, make_tagged_addr(cfg.tag_down_weights, q_off));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                };
                auto store_y = [&](const Job& jb, uint32_t buf) {
                    const auto& bk = sub_bks[jb.bk_idx];
                    dma_tmp = dn_ms->dma_y[bk.count - 1u][buf];
                    patch_dma_addr64(dma_tmp.data(), true,
                                     make_tagged_addr(cfg.tag_act,
                                                      cfg.offset_packed_out +
                                                          (static_cast<uint64_t>(bk.row_offset) * L + jb.n_abs) * 2ULL));
                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                };

                load_x(0u);
                load_w(jobs[0], 0u);
                for (size_t j = 0; j < jobs.size(); ++j) {
                    const auto& jb = jobs[j];
                    const uint32_t tm_idx = sub_bks[jb.bk_idx].count - 1u;
                    const uint32_t xb = jb.bk_idx & 1u;
                    const uint32_t buf = static_cast<uint32_t>(j & 1u);
                    st.parallel_begin();
                    if (j + 1u < jobs.size()) {
                        load_w(jobs[j + 1u], static_cast<uint32_t>((j + 1u) & 1u));
                        if (jobs[j + 1u].first_of_bk) load_x(jobs[j + 1u].bk_idx);
                    }
                    if (j > 0u) store_y(jobs[j - 1u], static_cast<uint32_t>((j - 1u) & 1u));
                    const auto& blk = dn_ms->bdc_dn[tm_idx][xb][buf];
                    st.emit_raw_bdc_block_dep(blk.bytes.data(), blk.bytes.size(), blk.cmd_offs);
                    st.parallel_end();
                }
                store_y(jobs.back(), static_cast<uint32_t>((jobs.size() - 1u) & 1u));
            }

            // Stage 3: 64-Lane Batched Double-Buffered Weighted Scatter-Reduce!
            if (cfg.emit_stage3_scatter) {
                emit_core_barrier(msg_after_down);
                const uint32_t mb = m_start[c];
                const uint32_t ml = m_len[c];
                if (use_batched_s3 && ml > 0u) {
                    uint32_t blk_idx = 0;
                    uint32_t prev_mb = 0;
                    const BatchedS3Raw* prev_br = nullptr;
                    for (uint32_t lm = 0; lm < ml; lm += s3_nb, ++blk_idx) {
                        const uint32_t cur_nb = std::min(s3_nb, ml - lm);
                        const BatchedS3Raw& br = (cur_nb == s3_nb) ? bs3_full : bs3_tail[c];
                        const uint32_t m_abs = mb + lm;
                        const uint32_t out_slot = blk_idx & 1u;

                        auto load_k_batch = [&](uint32_t k, uint32_t buf) {
                            if (cfg.offset_scatter_t != UINT64_MAX && L <= UINT16_MAX) {
                                DmaGatherDesc d;
                                d.src_data_format = DmaFormat::Bf16;
                                d.src_csize = d.dst_csize = kNpuNum;
                                d.src_cstride = w_lane;
                                d.src_hstride = static_cast<uint16_t>(L);
                                d.src_hsize = P;
                                d.src_wsize = d.dst_wsize = static_cast<uint16_t>(w_lane);
                                d.dst_hsize = d.index_hsize = cur_nb;
                                d.dst_cstride = cur_nb * w_lane_bf_eu;
                                d.dst_hstride = static_cast<uint16_t>(w_lane_bf_eu);
                                d.index_cstride = cur_nb;
                                d.src_addr = make_tagged_addr(cfg.tag_act, cfg.offset_packed_out);
                                d.dst_addr = make_lmem_dma_addr(br.v_tmpbf[buf]);
                                d.index_addr = make_tagged_addr(
                                    cfg.tag_routing,
                                    cfg.offset_scatter_t + (static_cast<uint64_t>(k) * cfg.M + m_abs) * 4ULL);
                                st.emit_dma_gather(d);
                            } else {
                                dma_tmp = br.s2l_row[buf];
                                for (uint32_t r = 0; r < cur_nb; ++r) {
                                    const uint32_t p = route.scatter_pos[static_cast<size_t>(m_abs + r) * K_top + k];
                                    patch_dma_addr64(dma_tmp.data(), false,
                                                     make_tagged_addr(cfg.tag_act,
                                                                      cfg.offset_packed_out + static_cast<uint64_t>(p) * L * 2ULL));
                                    patch_dma_addr64(dma_tmp.data(), true,
                                                     make_lmem_dma_addr(br.v_tmpbf[buf] + r * w_lane_bf_bytes));
                                    st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                                }
                            }
                            dma_tmp = br.s2l_w[buf];
                            patch_dma_addr64(dma_tmp.data(), false,
                                             make_tagged_addr(cfg.tag_routing,
                                                              cfg.offset_routing_w_t +
                                                                  (static_cast<uint64_t>(k) * cfg.M + m_abs) * 4ULL));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        };

                        st.parallel_begin();
                        load_k_batch(0u, 1u);
                        if (prev_br != nullptr) {
                            dma_tmp = prev_br->l2s_out[(blk_idx - 1u) & 1u];
                            patch_dma_addr64(dma_tmp.data(), true,
                                             make_tagged_addr(cfg.tag_act,
                                                              cfg.offset_latent_out + static_cast<uint64_t>(prev_mb) * L * 2ULL));
                            st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                        }
                        st.emit_raw_bdc_dep(br.zero_acc.data(), ArDesc::kSize);
                        st.parallel_end();

                        for (uint32_t k = 0; k < K_top; ++k) {
                            const uint32_t cur_buf = (k + 1u) & 1u;
                            const uint32_t nxt_buf = k & 1u;
                            st.parallel_begin();
                            if (k + 1u < K_top) load_k_batch(k + 1u, nxt_buf);
                            st.emit_raw_bdc_dep(br.cast_bf_to_tmp[cur_buf].data(), ArDesc::kSize);
                            st.emit_raw_bdc_dep(br.lbc_w[cur_buf].data(), CwBcDesc::kSize);
                            st.emit_raw_bdc_dep(br.mul_tmp_w[cur_buf].data(), ArDesc::kSize);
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
                                                          cfg.offset_latent_out + static_cast<uint64_t>(prev_mb) * L * 2ULL));
                        st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
                    }
                } else {
                    // Per-token 16-lane/core scatter-reduce (small M < 4 or unbatched fallback)
                    uint32_t sc = 0;
                    const uint32_t acc_f = sc;   sc += lmem_bytes(kNpuNum, w_lane, TiuPrec::Fp32);
                    const uint32_t part_bf = sc; sc += lmem_bytes(kNpuNum, w_lane, TiuPrec::Bf16);
                    const uint32_t part_f = sc;  sc += lmem_bytes(kNpuNum, w_lane, TiuPrec::Fp32);
                    for (uint32_t m = mb; m < mb + ml; ++m) {
                        for (uint32_t k = 0; k < K_top; ++k) {
                            const uint32_t p = route.scatter_pos[static_cast<size_t>(m) * K_top + k];
                            const float w = route.expert_weights[static_cast<size_t>(m) * K_top + k];
                            st.emit_dma_tensor(make_s2l_2d(kNpuNum, w_lane, w_lane, DmaFormat::Bf16, cfg.tag_act,
                                                           cfg.offset_packed_out + static_cast<uint64_t>(p) * L * 2ULL, part_bf));
                            emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, kNpuNum, w_lane, part_f, part_bf);
                            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, kNpuNum, w_lane, part_f, part_f, f32_bits(w));
                            if (k == 0u) {
                                emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, acc_f, part_f, f32_bits(0.0f));
                            } else {
                                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, kNpuNum, w_lane, acc_f, acc_f, part_f);
                            }
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, kNpuNum, w_lane, part_bf, acc_f);
                        st.emit_dma_tensor(make_l2s_2d(kNpuNum, w_lane, w_lane, DmaFormat::Bf16, part_bf, cfg.tag_act,
                                                       cfg.offset_latent_out + static_cast<uint64_t>(m) * L * 2ULL));
                    }
                }
            }

            if (cfg.emit_end_barrier) {
                emit_core_barrier(msg_end);
            }
            if (finalize_in_workers) {
                st.finalize();
                if (on_core_finalized) {
                    on_core_finalized(c, st.bdc_size(), st.gdma_size());
                }
            }
        };

        if (num_cores > 1u && (sub_bks.size() >= 8u || cfg.M >= 16u || finalize_in_workers)) {
            get_lhc_4core_pool().run_ncore(num_cores, assemble_core);
        } else {
            for (uint32_t c = 0; c < num_cores; ++c) assemble_core(c);
        }
        return peak_lmem;
    }

    // Legacy per-bucket path (when cross_bucket_zero_bubble == false; kept for A/B ablation & regression test)
    uint32_t peak_lmem = 0;

    // Stage 1: 4-core gather latent_in [M, L] -> packed_in [P, L]
    if (cfg.emit_stage1_gather) {
        uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
        partition_cores(P, num_cores, p_start, p_len, false);
        const uint32_t row_buf = 0;
        const uint32_t s1_peak = lmem_bytes(1u, L, TiuPrec::Bf16);
        peak_lmem = std::max(peak_lmem, s1_peak);
        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t p = p_start[c]; p < p_start[c] + p_len[c]; ++p) {
                const uint32_t tok = route.gather_tok[p];
                st.emit_dma_tensor(make_s2l_2d(1u, L, L, DmaFormat::Bf16, cfg.tag_act,
                                               cfg.offset_latent_in + static_cast<uint64_t>(tok) * L * 2ULL, row_buf));
                st.emit_dma_tensor(make_l2s_2d(1u, L, L, DmaFormat::Bf16, row_buf, cfg.tag_act,
                                               cfg.offset_packed_in + static_cast<uint64_t>(p) * L * 2ULL));
            }
        }
        cmd_buf.emit_all_cores_barrier(next_msg());
    }

    // Stage 2: Per active bucket Up + Soft-Capped ReLU^2 -> Down (using per-slice Dq2MatMul)
    const uint32_t up_sn = cfg.up_sliced.slice_n;
    const uint32_t up_grp_n = num_cores * up_sn;
    const uint32_t up_n_grps = F / up_grp_n;
    const uint32_t dn_sn = cfg.down_sliced.slice_n;
    const uint32_t dn_grp_n = num_cores * dn_sn;
    const uint32_t dn_n_grps = L / dn_grp_n;

    for (size_t bi = b_beg; bi < b_end; ++bi) {
        const auto& bk = route.buckets[bi];
        if (bk.count == 0) continue;
        const uint64_t e = bk.expert_id;
        const uint64_t in_off = cfg.offset_packed_in + static_cast<uint64_t>(bk.row_offset) * L * 2ULL;
        const uint64_t act_off = cfg.offset_packed_act +
                                 static_cast<uint64_t>(bk.row_offset - cfg.act_row_base) * F * 2ULL;
        const uint64_t out_off = cfg.offset_packed_out + static_cast<uint64_t>(bk.row_offset) * L * 2ULL;

        // 2a. UpProj across slice groups
        for (uint32_t g = 0; g < up_n_grps; ++g) {
            const uint32_t s0 = g * num_cores;
            Dq2MatMulConfig mm;
            mm.M = bk.count;
            mm.K = L;
            mm.N = up_grp_n;
            mm.group_size = cfg.group_size;
            mm.weight_bits = cfg.up_bits;
            mm.sym_zp_bf16 = cfg.up_sym_zp;
            mm.tag_input = cfg.tag_act;
            mm.offset_input = in_off;
            mm.tag_output = cfg.tag_act;
            mm.offset_output = act_off;
            mm.out_n_stride = F;
            mm.out_n_offset = g * up_grp_n;
            mm.tag_weight = cfg.tag_up_weights;
            mm.tag_scale_zp = cfg.tag_up_weights;
            mm.weight_per_core_sliced = true;
            mm.weight_lane_major_slice_n = cfg.up_sliced.lane_major ? up_sn : 0u;
            mm.offset_weight = cfg.up_sliced.w0_base + static_cast<uint64_t>(s0) * cfg.up_sliced.w0_slice_stride +
                               e * cfg.up_sliced.w0_exp_stride;
            mm.weight_core_stride = cfg.up_sliced.w0_slice_stride;
            if (cfg.up_sliced.p1_kb > 0) {
                mm.offset_weight_hi = cfg.up_sliced.w1_base + static_cast<uint64_t>(s0) * cfg.up_sliced.w1_slice_stride +
                                      e * cfg.up_sliced.w1_exp_stride;
                mm.weight_hi_core_stride = cfg.up_sliced.w1_slice_stride;
            }
            mm.offset_scale_zp = cfg.up_sliced.q_base + static_cast<uint64_t>(s0) * cfg.up_sliced.q_slice_stride +
                                 e * cfg.up_sliced.q_exp_stride;
            mm.scale_core_stride = cfg.up_sliced.q_slice_stride;
            mm.emit_barriers = false;
            peak_lmem = std::max(peak_lmem, emit_dq2_matmul_4core(cmd_buf, mm).peak_lmem_bytes_per_lane);
        }

        // Synchronize all cores before in-place ReluSqr: UpProj writes interleaved
        // slice groups [g*4*sn + c*sn] while ReluSqr partitions F contiguously across cores.
        cmd_buf.emit_all_cores_barrier(next_msg());

        // 2b. Soft-capped ReLU^2 in-place on act_off [bk.count, F]
        ReluSqrConfig rc;
        rc.M = bk.count;
        rc.N = F;
        rc.cap_limit = cfg.relu_cap_limit;
        rc.tag_input = cfg.tag_act;
        rc.tag_output = cfg.tag_act;
        rc.offset_input = act_off;
        rc.offset_output = act_off;
        rc.emit_end_barrier = true;
        rc.barrier_msg_id = next_msg();
        peak_lmem = std::max(peak_lmem, emit_relu_sqr_4core(cmd_buf, rc));

        // 2c. DownProj across slice groups
        for (uint32_t g = 0; g < dn_n_grps; ++g) {
            const uint32_t s0 = g * num_cores;
            Dq2MatMulConfig mm;
            mm.M = bk.count;
            mm.K = F;
            mm.N = dn_grp_n;
            mm.group_size = cfg.group_size;
            mm.weight_bits = cfg.down_bits;
            mm.sym_zp_bf16 = cfg.down_sym_zp;
            mm.tag_input = cfg.tag_act;
            mm.offset_input = act_off;
            mm.tag_output = cfg.tag_act;
            mm.offset_output = out_off;
            mm.out_n_stride = L;
            mm.out_n_offset = g * dn_grp_n;
            mm.tag_weight = cfg.tag_down_weights;
            mm.tag_scale_zp = cfg.tag_down_weights;
            mm.weight_per_core_sliced = true;
            mm.weight_lane_major_slice_n = cfg.down_sliced.lane_major ? dn_sn : 0u;
            mm.offset_weight = cfg.down_sliced.w0_base + static_cast<uint64_t>(s0) * cfg.down_sliced.w0_slice_stride +
                               e * cfg.down_sliced.w0_exp_stride;
            mm.weight_core_stride = cfg.down_sliced.w0_slice_stride;
            if (cfg.down_sliced.p1_kb > 0) {
                mm.offset_weight_hi = cfg.down_sliced.w1_base + static_cast<uint64_t>(s0) * cfg.down_sliced.w1_slice_stride +
                                      e * cfg.down_sliced.w1_exp_stride;
                mm.weight_hi_core_stride = cfg.down_sliced.w1_slice_stride;
            }
            mm.offset_scale_zp = cfg.down_sliced.q_base + static_cast<uint64_t>(s0) * cfg.down_sliced.q_slice_stride +
                                 e * cfg.down_sliced.q_exp_stride;
            mm.scale_core_stride = cfg.down_sliced.q_slice_stride;
            mm.emit_barriers = false;
            peak_lmem = std::max(peak_lmem, emit_dq2_matmul_4core(cmd_buf, mm).peak_lmem_bytes_per_lane);
        }
    }

    // Stage 3: 4-core weighted scatter-reduce packed_out [P, L] -> latent_out [M, L]
    if (cfg.emit_stage3_scatter) {
        cmd_buf.emit_all_cores_barrier(next_msg());
        uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
        partition_cores(cfg.M, num_cores, m_start, m_len, false);

        uint32_t cur = 0;
        const uint32_t acc_f = cur;  cur += lmem_bytes(1u, L, TiuPrec::Fp32);
        const uint32_t part_bf = cur;cur += lmem_bytes(1u, L, TiuPrec::Bf16);
        const uint32_t part_f = cur; cur += lmem_bytes(1u, L, TiuPrec::Fp32);
        peak_lmem = std::max(peak_lmem, cur);

        for (uint32_t c = 0; c < num_cores; ++c) {
            auto& st = cmd_buf.core(c);
            for (uint32_t m = m_start[c]; m < m_start[c] + m_len[c]; ++m) {
                for (uint32_t k = 0; k < K_top; ++k) {
                    const uint32_t p = route.scatter_pos[m * K_top + k];
                    const float w = route.expert_weights[m * K_top + k];
                    st.emit_dma_tensor(make_s2l_2d(1u, L, L, DmaFormat::Bf16, cfg.tag_act,
                                                   cfg.offset_packed_out + static_cast<uint64_t>(p) * L * 2ULL, part_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, L, part_f, part_bf);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, L, part_f, part_f, f32_bits(w));
                    if (k == 0u) {
                        emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, L, acc_f, part_f, f32_bits(0.0f));
                    } else {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, L, acc_f, acc_f, part_f);
                    }
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, L, part_bf, acc_f);
                st.emit_dma_tensor(make_l2s_2d(1u, L, L, DmaFormat::Bf16, part_bf, cfg.tag_act,
                                               cfg.offset_latent_out + static_cast<uint64_t>(m) * L * 2ULL));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }
    if (finalize_in_workers) {
        for (uint32_t c = 0; c < num_cores; ++c) {
            cmd_buf.core(c).finalize();
            if (on_core_finalized) {
                on_core_finalized(c, cmd_buf.core(c).bdc_size(), cmd_buf.core(c).gdma_size());
            }
        }
    }
    return peak_lmem;
}

// ============================================================================
// Pure C++17 FP32 CPU References for Unit Testing
// ============================================================================

void linear_hc_read_rmsnorm_ref_f32(const float* streams, const float* w_read, const float* norm_w,
                                    uint32_t M, uint32_t n_stream, uint32_t hidden, float eps,
                                    float* out) {
    for (uint32_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (uint32_t d = 0; d < hidden; ++d) {
            double s = 0.0;
            for (uint32_t st = 0; st < n_stream; ++st) {
                s += static_cast<double>(w_read[st]) * streams[(m * n_stream + st) * hidden + d];
            }
            out[m * hidden + d] = static_cast<float>(s);
            ss += s * s;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / hidden) + eps);
        for (uint32_t d = 0; d < hidden; ++d) {
            out[m * hidden + d] = out[m * hidden + d] * inv * norm_w[d];
        }
    }
}

void linear_hc_write_ref_f32(const float* streams_in, const float* update,
                             const float* mix, const float* w_write,
                             uint32_t M, uint32_t n_stream, uint32_t hidden,
                             float* streams_out) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t s_out = 0; s_out < n_stream; ++s_out) {
            for (uint32_t d = 0; d < hidden; ++d) {
                double acc = static_cast<double>(w_write[s_out]) * update[m * hidden + d];
                for (uint32_t s_in = 0; s_in < n_stream; ++s_in) {
                    acc += static_cast<double>(mix[s_out * n_stream + s_in]) *
                           streams_in[(m * n_stream + s_in) * hidden + d];
                }
                streams_out[(m * n_stream + s_out) * hidden + d] = static_cast<float>(acc);
            }
        }
    }
}

void relu_sqr_ref_f32(const float* in, uint32_t count, float cap_limit, float* out) {
    for (uint32_t i = 0; i < count; ++i) {
        float x = in[i];
        if (cap_limit > 0.0f) {
            x = cap_limit * std::tanh(x / cap_limit);
        }
        x = std::max(x, 0.0f);
        out[i] = x * x;
    }
}

void weighted_indexer_score_ref_f32(const float* q_idx, const float* k_cache,
                                    const float* w_idx, const float* mask,
                                    uint32_t M, uint32_t n_kv, uint32_t idx_n_heads,
                                    uint32_t idx_head_dim, float w_scale, float* out_scores) {
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t ik = 0; ik < n_kv; ++ik) {
            float sc = 0.0f;
            for (uint32_t h = 0; h < idx_n_heads; ++h) {
                double dot = 0.0;
                const float* qr = q_idx + (static_cast<size_t>(m) * idx_n_heads + h) * idx_head_dim;
                const float* kr = k_cache + static_cast<size_t>(ik) * idx_head_dim;
                for (uint32_t d = 0; d < idx_head_dim; ++d) dot += static_cast<double>(qr[d]) * kr[d];
                sc += std::max(static_cast<float>(dot), 0.0f) * (w_idx[m * idx_n_heads + h] * w_scale);
            }
            out_scores[static_cast<size_t>(m) * n_kv + ik] = sc + mask[static_cast<size_t>(m) * n_kv + ik];
        }
    }
}

void gdp_core_ref_f32(const float* q_in, const float* k_in, const float* v_in,
                      const float* g_out, const float* alpha, const float* beta,
                      const float* conv_w, const float* ssm_a, const float* dt_bias,
                      const float* ssm_norm, float* conv_state, float* rec_state,
                      uint32_t M, uint32_t n_seqs, uint32_t num_heads, uint32_t head_k_dim,
                      uint32_t head_v_dim, uint32_t r_steps, float rms_eps, float l2_eps,
                      bool has_decay_clamp, float decay_min, float* out) {
    const uint32_t T = M / n_seqs;
    const uint32_t q_dim = num_heads * head_k_dim;
    const uint32_t k_dim = r_steps * num_heads * head_k_dim;
    const uint32_t v_dim = r_steps * num_heads * head_v_dim;
    const uint32_t ch = q_dim + k_dim + v_dim;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(head_k_dim));

    for (uint32_t s = 0; s < n_seqs; ++s) {
        float* cs = conv_state + static_cast<size_t>(s) * 4u * ch;
        float* rs = rec_state + static_cast<size_t>(s) * num_heads * head_k_dim * head_k_dim;

        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t m = s * T + t;
            std::vector<float> qkv(ch, 0.0f);
            std::memcpy(qkv.data(), q_in + static_cast<size_t>(m) * q_dim, q_dim * sizeof(float));
            std::memcpy(qkv.data() + q_dim, k_in + static_cast<size_t>(m) * k_dim, k_dim * sizeof(float));
            std::memcpy(qkv.data() + q_dim + k_dim, v_in + static_cast<size_t>(m) * v_dim, v_dim * sizeof(float));

            std::vector<float> mixed(ch, 0.0f);
            for (uint32_t c = 0; c < ch; ++c) {
                const float r0 = cs[1u * ch + c];
                const float r1 = cs[2u * ch + c];
                const float r2 = cs[3u * ch + c];
                const float r3 = qkv[c];
                cs[1u * ch + c] = r1;
                cs[2u * ch + c] = r2;
                cs[3u * ch + c] = r3;
                const float v = r0 * conv_w[0u * ch + c] + r1 * conv_w[1u * ch + c] +
                                r2 * conv_w[2u * ch + c] + r3 * conv_w[3u * ch + c];
                mixed[c] = v / (1.0f + std::exp(-v));
            }

            for (uint32_t hh = 0; hh < num_heads; ++hh) {
                float a_in = alpha[m * num_heads + hh] + dt_bias[hh];
                float sp = (a_in > 0.0f ? a_in : 0.0f) + std::log1p(std::exp(-std::fabs(a_in)));
                float g = sp * ssm_a[hh];
                if (has_decay_clamp) g = std::max(decay_min, std::min(0.0f, g));
                const float exp_g = std::exp(g);

                float* S = rs + static_cast<size_t>(hh) * head_k_dim * head_k_dim;
                for (uint32_t vi = 0; vi < head_v_dim; ++vi) {
                    for (uint32_t ki = 0; ki < head_k_dim; ++ki) {
                        S[vi * head_k_dim + ki] *= exp_g;
                    }
                }

                for (uint32_t stp = 0; stp < r_steps; ++stp) {
                    const float* kp_raw = mixed.data() + q_dim + (stp * num_heads + hh) * head_k_dim;
                    const float* vp = mixed.data() + q_dim + k_dim + (stp * num_heads + hh) * head_v_dim;
                    double kn = 0.0;
                    for (uint32_t d = 0; d < head_k_dim; ++d) kn += static_cast<double>(kp_raw[d]) * kp_raw[d];
                    const float kinv = 1.0f / std::sqrt(static_cast<float>(kn) + l2_eps);
                    std::vector<float> k(head_k_dim);
                    for (uint32_t d = 0; d < head_k_dim; ++d) k[d] = kp_raw[d] * kinv;

                    const float b_raw = beta[(m * r_steps + stp) * num_heads + hh];
                    const float bv = 1.0f / (1.0f + std::exp(-b_raw));
                    for (uint32_t vi = 0; vi < head_v_dim; ++vi) {
                        double dot = 0.0;
                        for (uint32_t ki = 0; ki < head_k_dim; ++ki) {
                            dot += static_cast<double>(S[vi * head_k_dim + ki]) * k[ki];
                        }
                        const float delta = (vp[vi] - static_cast<float>(dot)) * bv;
                        for (uint32_t ki = 0; ki < head_k_dim; ++ki) {
                            S[vi * head_k_dim + ki] += delta * k[ki];
                        }
                    }
                }

                const float* qp_raw = mixed.data() + hh * head_k_dim;
                double qn = 0.0;
                for (uint32_t d = 0; d < head_k_dim; ++d) qn += static_cast<double>(qp_raw[d]) * qp_raw[d];
                const float qinv = q_scale / std::sqrt(static_cast<float>(qn) + l2_eps);

                std::vector<float> o(head_v_dim, 0.0f);
                double ss = 0.0;
                for (uint32_t vi = 0; vi < head_v_dim; ++vi) {
                    double ov = 0.0;
                    for (uint32_t ki = 0; ki < head_k_dim; ++ki) {
                        ov += static_cast<double>(S[vi * head_k_dim + ki]) * (qp_raw[ki] * qinv);
                    }
                    const float gz = g_out[m * num_heads * head_v_dim + hh * head_v_dim + vi];
                    const float silu_g = gz / (1.0f + std::exp(-gz));
                    o[vi] = static_cast<float>(ov) * silu_g;
                    ss += static_cast<double>(o[vi]) * o[vi];
                }
                const float rinv = 1.0f / std::sqrt(static_cast<float>(ss / head_v_dim) + rms_eps);
                for (uint32_t vi = 0; vi < head_v_dim; ++vi) {
                    out[m * num_heads * head_v_dim + hh * head_v_dim + vi] =
                        o[vi] * rinv * ssm_norm[hh * head_v_dim + vi];
                }
            }
        }
    }
}

} // namespace cv84x6
