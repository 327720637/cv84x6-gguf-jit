#include "cv84x6/jit_audio_encdec.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

namespace cv84x6 {

namespace {

inline uint32_t align64(uint32_t v) { return align_up(v, kEuBytes); }

inline uint32_t elem_bytes(TiuPrec p) {
    switch (p) {
        case TiuPrec::Fp32:
        case TiuPrec::Int32: return 4u;
        case TiuPrec::Bf16:
        case TiuPrec::Int16: return 2u;
        default: return 1u;
    }
}

inline uint32_t dma_elem_bytes(DmaFormat f) {
    switch (f) {
        case DmaFormat::Fp32:
        case DmaFormat::Int32: return 4u;
        case DmaFormat::Bf16:
        case DmaFormat::Fp16:
        case DmaFormat::Int16: return 2u;
        default: return 1u;
    }
}

inline uint32_t eu_align_elems(uint32_t w, TiuPrec p) {
    const uint32_t eb = elem_bytes(p);
    const uint32_t eu_e = kEuBytes / eb;
    return align_up(w, eu_e);
}

inline uint32_t eu_align_dma_elems(uint32_t w, DmaFormat f) {
    const uint32_t eb = dma_elem_bytes(f);
    const uint32_t eu_e = kEuBytes / eb;
    return align_up(w, eu_e);
}

inline uint32_t lmem_tensor_bytes(uint32_t c, uint32_t w, TiuPrec p) {
    const uint32_t c_per_lane = div_up(c, kNpuNum);
    const uint32_t c_stride = eu_align_elems(w, p);
    return align64(c_per_lane * c_stride * elem_bytes(p));
}

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// 2D DDR [c, w] (row stride `ddr_stride` elems) -> LMEM [1, c, 1, w] (EU-aligned)
DmaTensorDesc make_s2l_2d(uint32_t c, uint32_t w, uint32_t ddr_stride,
                          DmaFormat fmt, uint8_t tag, uint64_t ddr_off, uint32_t lmem_addr) {
    const uint32_t c_str = eu_align_dma_elems(w, fmt);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(c);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w);
    d.src_nstride = c * ddr_stride;
    d.src_cstride = ddr_stride;
    d.src_hstride = w;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(c);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w);
    d.dst_nstride = div_up(c, kNpuNum) * c_str;
    d.dst_cstride = c_str;
    d.dst_hstride = w;
    d.dst_wstride = 1;

    d.src_addr = make_tagged_addr(tag, ddr_off);
    d.dst_addr = make_lmem_dma_addr(lmem_addr);
    return d;
}

// 2D LMEM [1, c, 1, w] (EU-aligned) -> DDR [c, w] (row stride `ddr_stride` elems)
DmaTensorDesc make_l2s_2d(uint32_t c, uint32_t w, uint32_t ddr_stride,
                          DmaFormat fmt, uint32_t lmem_addr, uint8_t tag, uint64_t ddr_off) {
    const uint32_t c_str = eu_align_dma_elems(w, fmt);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = fmt;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(c);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(w);
    d.src_nstride = div_up(c, kNpuNum) * c_str;
    d.src_cstride = c_str;
    d.src_hstride = w;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(c);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(w);
    d.dst_nstride = c * ddr_stride;
    d.dst_cstride = ddr_stride;
    d.dst_hstride = w;
    d.dst_wstride = 1;

    d.src_addr = make_lmem_dma_addr(lmem_addr);
    d.dst_addr = make_tagged_addr(tag, ddr_off);
    return d;
}

Mm2Desc make_mm2(Mm2EuType eu_type, uint32_t res_c, uint32_t res_w,
                 uint32_t opd1_c, uint32_t opd1_w,
                 uint32_t opd0_addr, uint32_t opd1_addr, uint32_t res0_addr,
                 TiuPrec res_prec = TiuPrec::Fp32, bool res_add = false) {
    Mm2Desc m;
    m.tsk_eu_typ = eu_type;
    m.opt_opd0_prec = TiuPrec::Bf16;
    m.opt_opd1_prec = TiuPrec::Bf16;
    m.opt_res0_prec = res_prec;
    m.opt_opd2_const = 1;
    m.opt_res_add = res_add ? 1u : 0u;
    m.res0_c = static_cast<uint16_t>(res_c);
    m.res0_w = static_cast<uint16_t>(res_w);
    m.opd1_c = static_cast<uint16_t>(opd1_c);
    m.opd1_w = static_cast<uint16_t>(opd1_w);
    m.res0_addr = res0_addr;
    m.opd0_addr = opd0_addr;
    m.opd1_addr = opd1_addr;
    return m;
}

void emit_ar_bin(CoreCmdStream& st, ArEuType eu, TiuPrec prec,
                 uint32_t c, uint32_t w,
                 uint32_t dst, uint32_t src0, uint32_t src1) {
    ArDesc a;
    a.tsk_eu_typ = eu;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src0;
    a.opd1_addr = src1;
    st.emit_ar(a);
}

void emit_ar_const(CoreCmdStream& st, ArEuType eu, TiuPrec prec,
                   uint32_t c, uint32_t w,
                   uint32_t dst, uint32_t src0, uint32_t imm_bits) {
    ArDesc a;
    a.tsk_eu_typ = eu;
    a.tsk_opd_num = 2;
    a.opt_opd1_const = 1;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src0;
    a.opd1_addr = imm_bits;
    st.emit_ar(a);
}

void emit_ar_zero_f32(CoreCmdStream& st, uint32_t c, uint32_t w_f32, uint32_t dst) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Copy;
    a.tsk_opd_num = 1;
    a.opt_opd0_const = 1;
    a.opt_res0_prec = TiuPrec::Fp32;
    a.opt_opd0_prec = TiuPrec::Fp32;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
    a.res0_w = static_cast<uint16_t>(w_f32);
    a.res0_addr = dst;
    a.opd0_addr = 0u;
    st.emit_ar(a);
}

void emit_ar_cast(CoreCmdStream& st, TiuPrec dst_prec, TiuPrec src_prec,
                  uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Cast;
    a.tsk_opd_num = 1;
    a.opt_res0_prec = dst_prec;
    a.opt_opd0_prec = src_prec;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src;
    st.emit_ar(a);
}

// Broadcast opd1 [1, c, 1, 1] along W across [1, c, 1, w]
void emit_ar_bcast_w(CoreCmdStream& st, ArEuType eu, TiuPrec prec,
                     uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t src0, uint32_t src1_col) {
    const uint32_t s0_cstr = eu_align_elems(w, prec);
    const uint32_t s1_cstr = eu_align_elems(1, prec);
    ArDesc a;
    a.tsk_eu_typ = eu;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_res0_str = ShortStride::UserStride;
    a.short_opd0_str = ShortStride::UserStride;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src0;
    a.opd1_addr = src1_col;
    a.res0_n_str = div_up(c, kNpuNum) * s0_cstr;
    a.res0_c_str = s0_cstr;
    a.res0_h_str = w;
    a.res0_w_str = 1;
    a.opd0_n_str = a.res0_n_str;
    a.opd0_c_str = s0_cstr;
    a.opd0_h_str = w;
    a.opd0_w_str = 1;
    a.opd1_n_str = div_up(c, kNpuNum) * s1_cstr;
    a.opd1_c_str = s1_cstr;
    a.opd1_h_str = 0;
    a.opd1_w_str = 0;
    st.emit_ar(a);
}

// Broadcast opd1 [1, kNpuNum, 1, w] across C
void emit_ar_bcast_c(CoreCmdStream& st, ArEuType eu, TiuPrec prec,
                     uint32_t c, uint32_t w,
                     uint32_t dst, uint32_t src0, uint32_t src1_bc) {
    const uint32_t s_cstr = eu_align_elems(w, prec);
    ArDesc a;
    a.tsk_eu_typ = eu;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_res0_str = ShortStride::UserStride;
    a.short_opd0_str = ShortStride::UserStride;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = src0;
    a.opd1_addr = src1_bc;
    a.res0_n_str = div_up(c, kNpuNum) * s_cstr;
    a.res0_c_str = s_cstr;
    a.res0_h_str = w;
    a.res0_w_str = 1;
    a.opd0_n_str = a.res0_n_str;
    a.opd0_c_str = s_cstr;
    a.opd0_h_str = w;
    a.opd0_w_str = 1;
    a.opd1_n_str = 0;
    a.opd1_c_str = 0;
    a.opd1_h_str = w;
    a.opd1_w_str = 1;
    st.emit_ar(a);
}

void emit_lane_bcast(CoreCmdStream& st, TiuPrec prec, uint32_t w,
                     uint32_t dst_bc, uint32_t src_lane0) {
    CwBcDesc b;
    b.tsk_eu_typ = CwBcEuType::LBc;
    b.opt_res0_prec = prec;
    b.res0_n = 1;
    b.res0_c = kNpuNum;
    b.res0_h = 1;
    b.res0_w = static_cast<uint16_t>(w);
    b.opd0_c = 1;
    b.opd0_w = static_cast<uint16_t>(w);
    b.res0_addr = dst_bc;
    b.opd0_addr = src_lane0;
    st.emit_cw_bc(b);
}

void emit_reduce_w(CoreCmdStream& st, ReduceEuType eu, TiuPrec prec,
                   uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ReduceDesc r;
    r.tsk_eu_typ = eu;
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

void emit_rcp_pos_fp32(CoreCmdStream& st, uint32_t c, uint32_t w,
                       uint32_t dst, uint32_t src) {
    SfuDesc s;
    s.tsk_eu_typ = SfuEuType::Rsqrt;
    s.opt_res0_prec = TiuPrec::Fp32;
    s.opt_opd0_prec = TiuPrec::Fp32;
    s.opd2_n_str = 2; // 3 NR iterations -> full FP32 accuracy
    s.res0_n = 1;
    s.res0_c = static_cast<uint16_t>(c);
    s.res0_h = 1;
    s.res0_w = static_cast<uint16_t>(w);
    s.res0_addr = dst;
    s.opd0_addr = src;
    st.emit_sfu(s);
    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, dst, dst, dst);
}

void split_range_across_cores(uint32_t total, uint32_t num_cores, uint32_t unit,
                              uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        out_start[c] = 0;
        out_len[c] = 0;
    }
    const uint32_t units = total / unit;
    const uint32_t base = units / num_cores;
    const uint32_t rem = units % num_cores;
    uint32_t cur = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t u = base + (c < rem ? 1u : 0u);
        out_start[c] = cur * unit;
        out_len[c] = u * unit;
        cur += u;
    }
}

} // namespace

// ============================================================================
// 1. Generic 1/2/4-Core 1D Convolution (Zero-Im2Col Strided GDMA + FP32 Acc)
// ============================================================================

uint32_t conv1d_output_length(uint32_t L_in, uint32_t kernel_size,
                              uint32_t stride, uint32_t padding, uint32_t dilation) {
    if (L_in == 0 || kernel_size == 0 || stride == 0 || dilation == 0) {
        throw std::invalid_argument("conv1d_output_length: invalid zero parameter");
    }
    const uint64_t eff_k = static_cast<uint64_t>(dilation) * (kernel_size - 1u) + 1u;
    const uint64_t padded = static_cast<uint64_t>(L_in) + 2ULL * padding;
    if (padded < eff_k) {
        throw std::invalid_argument("conv1d_output_length: padded input shorter than kernel");
    }
    return static_cast<uint32_t>((padded - eff_k) / stride + 1ULL);
}

void plan_conv1d_input_padding(uint32_t L_in, uint32_t kernel_size,
                               uint32_t stride, uint32_t padding, uint32_t dilation,
                               uint32_t& out_l_out, uint32_t& out_pad_right, uint32_t& out_l_pad) {
    out_l_out = conv1d_output_length(L_in, kernel_size, stride, padding, dilation);
    const uint64_t max_tap = static_cast<uint64_t>(out_l_out - 1u) * stride +
                             static_cast<uint64_t>(kernel_size - 1u) * dilation;
    const uint64_t min_needed = max_tap + 1ULL;
    const uint64_t base_end = static_cast<uint64_t>(padding) + L_in;
    out_pad_right = (min_needed > base_end) ? static_cast<uint32_t>(min_needed - base_end) : 0u;
    out_l_pad = padding + L_in + out_pad_right;
}

uint32_t emit_conv1d_4core(MultiCoreCmdBuffer& cmd_buf, const Conv1dConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.L_in == 0 || cfg.C_in == 0 || cfg.C_out == 0 ||
        (cfg.C_in % 16u) != 0 || (cfg.C_out % 16u) != 0 ||
        cfg.kernel_size == 0 || cfg.stride == 0 || cfg.dilation == 0) {
        throw std::invalid_argument("Conv1dConfig: invalid dimensions");
    }

    uint32_t L_out = 0, pad_right = 0, L_pad = 0;
    plan_conv1d_input_padding(cfg.L_in, cfg.kernel_size, cfg.stride, cfg.padding, cfg.dilation,
                              L_out, pad_right, L_pad);

    uint32_t core_n_start[kCoreNum]{};
    uint32_t core_n_len[kCoreNum]{};
    split_range_across_cores(cfg.C_out, num_cores, 16u, core_n_start, core_n_len);

    uint32_t max_core_n = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        max_core_n = std::max(max_core_n, core_n_len[c]);
    }
    if (max_core_n == 0) {
        throw std::invalid_argument("Conv1dConfig: empty output channel partition");
    }

    // Select double-buffered LMEM tiling (tm, tk, tn) strictly <= 256 KiB/lane.
    struct ConvLmem {
        uint32_t x_addr[2] = {0, 0};
        uint32_t w_addr[2] = {0, 0};
        uint32_t y_f32_addr = 0;
        uint32_t y_bf_addr = 0;
        uint32_t bias0_addr = 0;
        uint32_t bias_bc_addr = 0;
        uint32_t post_base = 0;
        uint32_t post_stride = 0;
        uint32_t total_bytes = 0;
    };

    const bool has_act = (cfg.post_act != MatMulPostAct::None);
    const uint32_t post_f32_slots = (cfg.post_act == MatMulPostAct::GeluErf) ? 6u
                                  : (cfg.post_act == MatMulPostAct::GeluTanh ||
                                     cfg.post_act == MatMulPostAct::Sigmoid) ? 5u
                                  : (cfg.post_act == MatMulPostAct::Relu ? 1u : 0u);

    auto plan_lmem = [&](uint32_t tm, uint32_t tk, uint32_t tn, uint32_t post_tm) -> ConvLmem {
        ConvLmem lm;
        uint32_t cur = 0;
        auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
        lm.x_addr[0] = alloc(lmem_tensor_bytes(tm, tk, TiuPrec::Bf16));
        lm.x_addr[1] = alloc(lmem_tensor_bytes(tm, tk, TiuPrec::Bf16));
        lm.w_addr[0] = alloc(lmem_tensor_bytes(tn, tk, TiuPrec::Bf16));
        lm.w_addr[1] = alloc(lmem_tensor_bytes(tn, tk, TiuPrec::Bf16));
        lm.y_f32_addr = alloc(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32));
        lm.y_bf_addr = alloc(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16));
        if (cfg.has_bias) {
            lm.bias0_addr = alloc(lmem_tensor_bytes(1, tn, TiuPrec::Fp32));
            lm.bias_bc_addr = alloc(lmem_tensor_bytes(kNpuNum, tn, TiuPrec::Fp32));
        }
        if (has_act) {
            lm.post_stride = lmem_tensor_bytes(post_tm, tn, TiuPrec::Fp32);
            lm.post_base = alloc(post_f32_slots * lm.post_stride);
        }
        lm.total_bytes = cur;
        return lm;
    };

    uint32_t chosen_tm = 0, chosen_tk = 0, chosen_tn = 0, chosen_post_tm = 0;
    ConvLmem lmem{};
    const uint32_t tm_cands[] = {128u, 64u, 32u, 16u};
    const uint32_t tn_cands[] = {128u, 64u, 32u, 16u};
    const uint32_t tk_cands[] = {256u, 128u, 80u, 64u, 32u, 16u};

    for (uint32_t tm_c : tm_cands) {
        const uint32_t tm = std::min(tm_c, L_out);
        for (uint32_t tn_c : tn_cands) {
            const uint32_t tn = std::min(tn_c, max_core_n);
            if ((tn % 16u) != 0) continue;
            for (uint32_t tk_c : tk_cands) {
                const uint32_t tk = std::min(tk_c, cfg.C_in);
                if ((tk % 16u) != 0) continue;
                const uint32_t post_tm = std::min(tm, 32u);
                const auto cand = plan_lmem(tm, tk, tn, post_tm);
                if (cand.total_bytes <= kLaneSize) {
                    chosen_tm = tm;
                    chosen_tk = tk;
                    chosen_tn = tn;
                    chosen_post_tm = post_tm;
                    lmem = cand;
                    break;
                }
            }
            if (chosen_tm != 0) break;
        }
        if (chosen_tm != 0) break;
    }

    if (chosen_tm == 0) {
        // Guaranteed fallback tile: tm=16, tk=16, tn=16
        chosen_tm = std::min(16u, L_out);
        chosen_tk = 16u;
        chosen_tn = 16u;
        chosen_post_tm = chosen_tm;
        lmem = plan_lmem(chosen_tm, chosen_tk, chosen_tn, chosen_post_tm);
        if (lmem.total_bytes > kLaneSize) {
            throw std::runtime_error("emit_conv1d_4core: LMEM exceeds 256 KiB/lane");
        }
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
    }

    // Zero leading/trailing pad rows in X_pad on Core 0 before all cores read X_pad.
    if (cfg.auto_zero_pad_rows && (cfg.padding > 0 || pad_right > 0)) {
        auto& st0 = cmd_buf.core(0);
        const uint32_t zero_w_f32 = chosen_tk / 2u; // chosen_tk BF16 elems == chosen_tk/2 F32 elems
        auto zero_rows = [&](uint32_t row_start, uint32_t n_rows) {
            for (uint32_t r = 0; r < n_rows; r += chosen_tm) {
                const uint32_t cr = std::min(chosen_tm, n_rows - r);
                for (uint32_t k0 = 0; k0 < cfg.C_in; k0 += chosen_tk) {
                    const uint32_t ck = std::min(chosen_tk, cfg.C_in - k0);
                    emit_ar_zero_f32(st0, cr, std::min(zero_w_f32, ck / 2u), lmem.x_addr[0]);
                    const uint64_t dst_off = cfg.offset_input +
                        (static_cast<uint64_t>(row_start + r) * cfg.C_in + k0) * 2ULL;
                    st0.emit_dma_tensor(make_l2s_2d(cr, ck, cfg.C_in, DmaFormat::Bf16,
                                                    lmem.x_addr[0], cfg.tag_input, dst_off));
                }
            }
        };
        if (cfg.padding > 0) zero_rows(0, cfg.padding);
        if (pad_right > 0) zero_rows(cfg.padding + cfg.L_in, pad_right);
        cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
    }

    const uint64_t tap_weight_stride_bytes = static_cast<uint64_t>(cfg.C_out) * cfg.C_in * 2ULL;
    const uint32_t num_k_tiles = div_up(cfg.C_in, chosen_tk);
    const uint32_t total_steps = cfg.kernel_size * num_k_tiles;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t n_base = core_n_start[c];
        const uint32_t n_len = core_n_len[c];
        if (n_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t n_loc = 0; n_loc < n_len; n_loc += chosen_tn) {
            const uint32_t tn = std::min(chosen_tn, n_len - n_loc);
            const uint32_t n_abs = n_base + n_loc;

            if (cfg.has_bias) {
                st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C_out, DmaFormat::Fp32,
                                               cfg.tag_bias,
                                               cfg.offset_bias + static_cast<uint64_t>(n_abs) * 4ULL,
                                               lmem.bias0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, lmem.bias_bc_addr, lmem.bias0_addr);
            }

            const uint32_t tn_f32_eu_bytes = eu_align_elems(tn, TiuPrec::Fp32) * 4u;
            const uint32_t tn_bf_eu_bytes = eu_align_elems(tn, TiuPrec::Bf16) * 2u;

            for (uint32_t t0 = 0; t0 < L_out; t0 += chosen_tm) {
                const uint32_t tm = std::min(chosen_tm, L_out - t0);

                auto load_step = [&](uint32_t step) {
                    const uint32_t tap = step / num_k_tiles;
                    const uint32_t kt = step % num_k_tiles;
                    const uint32_t k0 = kt * chosen_tk;
                    const uint32_t tk = std::min(chosen_tk, cfg.C_in - k0);
                    const uint32_t slot = step & 1u;

                    // Strided 2D GDMA reads tm input rows spaced by `cfg.stride * cfg.C_in` directly!
                    const uint64_t x_row = static_cast<uint64_t>(t0) * cfg.stride +
                                           static_cast<uint64_t>(tap) * cfg.dilation;
                    const uint64_t x_off = cfg.offset_input + (x_row * cfg.C_in + k0) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, tk, cfg.stride * cfg.C_in, DmaFormat::Bf16,
                                                   cfg.tag_input, x_off, lmem.x_addr[slot]));

                    const uint64_t w_off = cfg.offset_weight +
                                           static_cast<uint64_t>(tap) * tap_weight_stride_bytes +
                                           (static_cast<uint64_t>(n_abs) * cfg.C_in + k0) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tn, tk, cfg.C_in, DmaFormat::Bf16,
                                                   cfg.tag_weight, w_off, lmem.w_addr[slot]));
                };

                load_step(0);
                for (uint32_t step = 0; step < total_steps; ++step) {
                    const uint32_t kt = step % num_k_tiles;
                    const uint32_t k0 = kt * chosen_tk;
                    const uint32_t tk = std::min(chosen_tk, cfg.C_in - k0);
                    const uint32_t slot = step & 1u;

                    st.parallel_begin();
                    if (step + 1 < total_steps) {
                        load_step(step + 1);
                    }
                    st.emit_mm2(make_mm2(Mm2EuType::NT, tm, tn, tn, tk,
                                         lmem.x_addr[slot], lmem.w_addr[slot],
                                         lmem.y_f32_addr, TiuPrec::Fp32, /*res_add=*/(step > 0)));
                    st.parallel_end();
                }

                // Bias + optional GELU activation + BF16 cast
                if (!has_act) {
                    if (cfg.has_bias) {
                        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, tn,
                                        lmem.y_f32_addr, lmem.y_f32_addr, lmem.bias_bc_addr);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn,
                                 lmem.y_bf_addr, lmem.y_f32_addr);
                } else {
                    const uint32_t f0 = lmem.post_base;
                    const uint32_t f1 = f0 + lmem.post_stride;
                    const uint32_t f2 = f1 + lmem.post_stride;
                    const uint32_t f3 = f2 + lmem.post_stride;
                    const uint32_t f4 = f3 + lmem.post_stride;
                    const uint32_t f5 = f4 + lmem.post_stride;
                    for (uint32_t r0 = 0; r0 < tm; r0 += chosen_post_tm) {
                        const uint32_t cur_r = std::min(chosen_post_tm, tm - r0);
                        const uint32_t src_strip = lmem.y_f32_addr + (r0 / kNpuNum) * tn_f32_eu_bytes;
                        const uint32_t dst_strip = lmem.y_bf_addr + (r0 / kNpuNum) * tn_bf_eu_bytes;
                        uint32_t cur_f = src_strip;
                        if (cfg.has_bias) {
                            emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_r, tn,
                                            f0, src_strip, lmem.bias_bc_addr);
                            cur_f = f0;
                        }
                        if (cfg.post_act == MatMulPostAct::GeluTanh) {
                            emit_lmem_fp32_gelu_tanh(st, cur_r, tn, cur_f, f0, f1, f2, f3, f4);
                        } else if (cfg.post_act == MatMulPostAct::GeluErf) {
                            emit_lmem_fp32_gelu_erf(st, cur_r, tn, cur_f, f0, f1, f2, f3, f4, f5);
                        } else if (cfg.post_act == MatMulPostAct::Relu) {
                            emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, cur_r, tn, f0, cur_f, f32_bits(0.0f));
                        } else if (cfg.post_act == MatMulPostAct::Sigmoid) {
                            emit_lmem_fp32_sigmoid(st, cur_r, tn, cur_f, f0, f1, f2, f3, f4);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_r, tn, dst_strip, f0);
                    }
                }

                const uint64_t out_off = cfg.offset_output +
                    (static_cast<uint64_t>(cfg.out_row_offset + t0) * cfg.C_out + n_abs) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(tm, tn, cfg.C_out, DmaFormat::Bf16,
                                               lmem.y_bf_addr, cfg.tag_output, out_off));
            }
        }
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.end_msg_id);
    }
    return lmem.total_bytes;
}

// ============================================================================
// 2. Generic 1/2/4-Core 2D BF16 Transpose (+ optional BF16 Add)
// ============================================================================

uint32_t emit_transpose_2d_4core(MultiCoreCmdBuffer& cmd_buf, const Transpose2dBf16Config& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.rows == 0 || cfg.cols == 0) {
        throw std::invalid_argument("Transpose2dBf16Config: rows and cols must be > 0");
    }

    constexpr uint32_t kTileR = 64u;
    constexpr uint32_t kTileC = 64u;
    const uint32_t tr = std::min(kTileR, cfg.rows);
    const uint32_t tc = std::min(kTileC, cfg.cols);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t src_addr = alloc(lmem_tensor_bytes(tr, tc, TiuPrec::Bf16));
    const uint32_t dst_addr = alloc(lmem_tensor_bytes(tc, tr, TiuPrec::Bf16));
    const uint32_t add_bf_addr = cfg.has_add ? alloc(lmem_tensor_bytes(tc, tr, TiuPrec::Bf16)) : 0u;
    const uint32_t f0_addr = cfg.has_add ? alloc(lmem_tensor_bytes(tc, tr, TiuPrec::Fp32)) : 0u;
    const uint32_t f1_addr = cfg.has_add ? alloc(lmem_tensor_bytes(tc, tr, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_transpose_2d_4core: LMEM exceeds 256 KiB/lane");
    }

    uint32_t core_c_start[kCoreNum]{};
    uint32_t core_c_len[kCoreNum]{};
    split_range_across_cores(cfg.cols, num_cores, 1u, core_c_start, core_c_len);

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t c_base = core_c_start[c];
        const uint32_t c_len = core_c_len[c];
        if (c_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t cl = 0; cl < c_len; cl += tc) {
            const uint32_t cur_c = std::min(tc, c_len - cl);
            const uint32_t c_abs = c_base + cl;
            for (uint32_t r0 = 0; r0 < cfg.rows; r0 += tr) {
                const uint32_t cur_r = std::min(tr, cfg.rows - r0);
                const uint64_t in_off = cfg.offset_input +
                    (static_cast<uint64_t>(r0) * cfg.cols + c_abs) * 2ULL;
                const uint64_t out_off = cfg.offset_output +
                    (static_cast<uint64_t>(c_abs) * cfg.rows + r0) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(cur_r, cur_c, cfg.cols, DmaFormat::Bf16,
                                               cfg.tag_input, in_off, src_addr));
                CwBcDesc ts;
                ts.tsk_eu_typ = CwBcEuType::WcTs;
                ts.opt_res0_prec = TiuPrec::Bf16;
                ts.res0_n = 1;
                ts.res0_c = static_cast<uint16_t>(cur_c);
                ts.res0_h = 1;
                ts.res0_w = static_cast<uint16_t>(cur_r);
                ts.opd0_c = static_cast<uint16_t>(cur_r);
                ts.opd0_w = static_cast<uint16_t>(cur_c);
                ts.res0_addr = dst_addr;
                ts.opd0_addr = src_addr;
                st.emit_cw_bc(ts);

                if (cfg.has_add) {
                    const uint64_t add_off = cfg.offset_add +
                        (static_cast<uint64_t>(c_abs) * cfg.rows + r0) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(cur_c, cur_r, cfg.rows, DmaFormat::Bf16,
                                                   cfg.tag_add, add_off, add_bf_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_c, cur_r, f0_addr, dst_addr);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_c, cur_r, f1_addr, add_bf_addr);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_c, cur_r, f0_addr, f0_addr, f1_addr);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_c, cur_r, dst_addr, f0_addr);
                }

                st.emit_dma_tensor(make_l2s_2d(cur_c, cur_r, cfg.rows, DmaFormat::Bf16,
                                               dst_addr, cfg.tag_output, out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 3. Generic 1/2/4-Core Multi-Head Audio / Enc-Dec Attention & Cross-KV Packer
// ============================================================================

void plan_audio_attn_scratch(uint32_t S_kv, uint32_t head_dim,
                             uint32_t& out_s_pad, uint32_t& out_b_kv) {
    uint32_t b_kv = (head_dim <= 64u) ? 256u : 128u;
    if (S_kv <= 64u) b_kv = 64u;
    else if (S_kv <= 128u) b_kv = 128u;
    out_b_kv = b_kv;
    out_s_pad = align_up(std::max(1u, S_kv), b_kv);
}

uint32_t emit_cross_kv_pack_4core(MultiCoreCmdBuffer& cmd_buf, const CrossKvPackConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.S_kv == 0 || cfg.n_heads == 0 || cfg.head_dim == 0 || (cfg.head_dim % 8u) != 0) {
        throw std::invalid_argument("CrossKvPackConfig: invalid dimensions");
    }

    uint32_t S_pad = 0, B_kv = 0;
    plan_audio_attn_scratch(cfg.S_kv, cfg.head_dim, S_pad, B_kv);
    const uint32_t D = cfg.head_dim;
    const uint32_t H = cfg.n_heads * D;
    const uint32_t B_r = std::min<uint32_t>(std::max(cfg.S_kv, S_pad - cfg.S_kv), 128u);
    const bool do_scale = (cfg.k_scale != 1.0f);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t bf_addr = alloc(lmem_tensor_bytes(B_r, D, TiuPrec::Bf16));
    const uint32_t f32_addr = do_scale ? alloc(lmem_tensor_bytes(B_r, D, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_cross_kv_pack_4core: LMEM exceeds 256 KiB/lane");
    }

    uint32_t core_h_start[kCoreNum]{};
    uint32_t core_h_len[kCoreNum]{};
    split_range_across_cores(cfg.n_heads, num_cores, 1u, core_h_start, core_h_len);

    const uint64_t head_stride_bytes = static_cast<uint64_t>(S_pad) * D * 2ULL;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t h0 = core_h_start[c];
        const uint32_t h_cnt = core_h_len[c];
        if (h_cnt == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t lh = 0; lh < h_cnt; ++lh) {
            const uint32_t h = h0 + lh;
            const uint64_t h_dst_base = static_cast<uint64_t>(h) * head_stride_bytes;

            for (uint32_t r = 0; r < cfg.S_kv; r += B_r) {
                const uint32_t cr = std::min(B_r, cfg.S_kv - r);
                const uint64_t src_off = (static_cast<uint64_t>(r) * H + h * D) * 2ULL;
                const uint64_t dst_off = h_dst_base + static_cast<uint64_t>(r) * D * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(cr, D, H, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_k_in + src_off, bf_addr));
                if (do_scale) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cr, D, f32_addr, bf_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cr, D,
                                  f32_addr, f32_addr, f32_bits(cfg.k_scale));
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cr, D, bf_addr, f32_addr);
                }
                st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                               bf_addr, cfg.tag_kv_k, cfg.offset_kv_k + dst_off));

                st.emit_dma_tensor(make_s2l_2d(cr, D, H, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_v_in + src_off, bf_addr));
                st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                               bf_addr, cfg.tag_kv_v, cfg.offset_kv_v + dst_off));
            }

            // Zero-fill padded tail rows [S_kv .. S_pad) for strict NaN-poison safety.
            if (S_pad > cfg.S_kv) {
                const uint32_t tail = S_pad - cfg.S_kv;
                const uint32_t zero_w_f32 = D / 2u;
                for (uint32_t r = 0; r < tail; r += B_r) {
                    const uint32_t cr = std::min(B_r, tail - r);
                    const uint64_t dst_off = h_dst_base + static_cast<uint64_t>(cfg.S_kv + r) * D * 2ULL;
                    emit_ar_zero_f32(st, cr, zero_w_f32, bf_addr);
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   bf_addr, cfg.tag_kv_k, cfg.offset_kv_k + dst_off));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   bf_addr, cfg.tag_kv_v, cfg.offset_kv_v + dst_off));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_audio_attn_4core(MultiCoreCmdBuffer& cmd_buf, const AudioAttentionConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.S_q == 0 || cfg.S_kv == 0 || cfg.n_heads == 0 ||
        cfg.head_dim == 0 || (cfg.head_dim % 8u) != 0) {
        throw std::invalid_argument("AudioAttentionConfig: invalid dimensions");
    }

    const uint32_t S_q = cfg.S_q;
    const uint32_t S_kv = cfg.S_kv;
    const uint32_t D = cfg.head_dim;
    const uint32_t H = cfg.n_heads * D;
    const float attn_scale = (cfg.attn_scale > 0.0f)
                                 ? cfg.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(D)));

    uint32_t S_pad = 0, B_kv = 0;
    plan_audio_attn_scratch(S_kv, D, S_pad, B_kv);
    const uint32_t kv_stride = (cfg.kv_stride_seq > 0u) ? cfg.kv_stride_seq : S_pad;
    if (kv_stride < S_pad) {
        throw std::invalid_argument("AudioAttentionConfig: kv_stride_seq < S_kv_pad");
    }
    if (cfg.write_kv_to_cache && (cfg.kv_write_pos + S_q > kv_stride)) {
        throw std::invalid_argument("AudioAttentionConfig: kv_write_pos + S_q exceeds kv_stride_seq");
    }

    const uint32_t num_kv_blocks = S_pad / B_kv;
    const bool has_tail_pad = (!cfg.has_attn_mask && S_pad > S_kv);
    const uint64_t kv_head_stride_bytes = static_cast<uint64_t>(kv_stride) * D * 2ULL;

    uint32_t B_q = std::min<uint32_t>(std::max(S_q, cfg.kv_already_head_major ? S_q : S_kv), 128u);
    auto calc_lmem = [&](uint32_t bq) -> uint32_t {
        uint32_t cur = 0;
        auto add = [&](uint32_t sz) { cur += align64(sz); };
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));      // qk_bf
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));      // qk_f32 (optional q/k scale)
        add(2u * lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));// k_blk[2]
        add(2u * lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16));// v_blk[2]
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Bf16));   // s_bf
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));   // s_f32
        add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));   // p_f32
        add(3u * lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32));// exp_t[3]
        if (cfg.has_attn_mask) {
            add(lmem_tensor_bytes(bq, B_kv, TiuPrec::Fp32)); // mask_blk
        } else if (has_tail_pad) {
            add(lmem_tensor_bytes(1, B_kv, TiuPrec::Fp32));
            add(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32));
        }
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));      // o_acc
        add(lmem_tensor_bytes(bq, D, TiuPrec::Bf16));      // pv_bf
        add(lmem_tensor_bytes(bq, D, TiuPrec::Fp32));      // pv_f32
        add(9u * lmem_tensor_bytes(bq, 1, TiuPrec::Fp32)); // online softmax cols
        return cur;
    };
    while (calc_lmem(B_q) > kLaneSize && B_q > 16u) {
        B_q = std::max<uint32_t>(16u, B_q / 2u);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t qk_bf_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16));
    const uint32_t qk_f32_addr = alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32));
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
    const uint32_t p_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t0_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t1_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t2_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t mask_blk_addr = cfg.has_attn_mask
                                       ? alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32))
                                       : 0u;
    const uint32_t tmask0_addr = has_tail_pad ? alloc(lmem_tensor_bytes(1, B_kv, TiuPrec::Fp32)) : 0u;
    const uint32_t tmask_bc_addr = has_tail_pad ? alloc(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32)) : 0u;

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
        throw std::runtime_error("emit_audio_attn_4core: LMEM exceeds 256 KiB/lane");
    }

    uint32_t core_h_start[kCoreNum]{};
    uint32_t core_h_len[kCoreNum]{};
    split_range_across_cores(cfg.n_heads, num_cores, 1u, core_h_start, core_h_len);

    const bool do_q_scale = (cfg.q_scale != 1.0f);
    const bool do_k_scale = (cfg.k_scale != 1.0f);

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t h0 = core_h_start[c];
        const uint32_t h_cnt = core_h_len[c];
        if (h_cnt == 0) continue;
        auto& st = cmd_buf.core(c);

        if (has_tail_pad) {
            st.emit_dma_tensor(make_s2l_2d(1, B_kv, B_kv, DmaFormat::Fp32,
                                           cfg.tag_mask, cfg.offset_mask, tmask0_addr));
            emit_lane_bcast(st, TiuPrec::Fp32, B_kv, tmask_bc_addr, tmask0_addr);
        }

        for (uint32_t lh = 0; lh < h_cnt; ++lh) {
            const uint32_t h = h0 + lh;
            const uint64_t head_kv_off = static_cast<uint64_t>(h) * kv_head_stride_bytes;

            // Step A: Pack/write K and V into head-major KV storage (skipped for persistent Cross-KV).
            if (!cfg.kv_already_head_major) {
                for (uint32_t m_off = 0; m_off < S_kv; m_off += B_q) {
                    const uint32_t tm = std::min(B_q, S_kv - m_off);
                    const uint64_t src_off = (static_cast<uint64_t>(m_off) * H + h * D) * 2ULL;
                    const uint64_t dst_off = head_kv_off + static_cast<uint64_t>(m_off) * D * 2ULL;

                    st.emit_dma_tensor(make_s2l_2d(tm, D, H, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_k_in + src_off, qk_bf_addr));
                    if (do_k_scale) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, D,
                                      qk_f32_addr, qk_f32_addr, f32_bits(cfg.k_scale));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_f32_addr);
                    }
                    st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_kv_k, cfg.offset_kv_k + dst_off));

                    st.emit_dma_tensor(make_s2l_2d(tm, D, H, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_v_in + src_off, qk_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, cfg.tag_kv_v, cfg.offset_kv_v + dst_off));
                }
                if (S_pad > S_kv) {
                    const uint32_t tail_rows = S_pad - S_kv;
                    const uint32_t zero_w_f32 = D / 2u;
                    for (uint32_t r_off = 0; r_off < tail_rows; r_off += B_q) {
                        const uint32_t zr = std::min(B_q, tail_rows - r_off);
                        const uint64_t dst_off = head_kv_off + static_cast<uint64_t>(S_kv + r_off) * D * 2ULL;
                        emit_ar_zero_f32(st, zr, zero_w_f32, qk_bf_addr);
                        st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_kv_k, cfg.offset_kv_k + dst_off));
                        st.emit_dma_tensor(make_l2s_2d(zr, D, D, DmaFormat::Bf16,
                                                       qk_bf_addr, cfg.tag_kv_v, cfg.offset_kv_v + dst_off));
                    }
                }
            } else if (cfg.write_kv_to_cache) {
                const uint8_t w_tag_k = cfg.tag_kv_k_write ? cfg.tag_kv_k_write : cfg.tag_kv_k;
                const uint8_t w_tag_v = cfg.tag_kv_v_write ? cfg.tag_kv_v_write : cfg.tag_kv_v;
                const uint64_t w_base_k = cfg.tag_kv_k_write
                                              ? (cfg.offset_kv_k_write + cfg.kv_write_rem_bytes)
                                              : (cfg.offset_kv_k + static_cast<uint64_t>(cfg.kv_write_pos) * D * 2ULL);
                const uint64_t w_base_v = cfg.tag_kv_v_write
                                              ? (cfg.offset_kv_v_write + cfg.kv_write_rem_bytes)
                                              : (cfg.offset_kv_v + static_cast<uint64_t>(cfg.kv_write_pos) * D * 2ULL);
                for (uint32_t m_off = 0; m_off < S_q; m_off += B_q) {
                    const uint32_t tm = std::min(B_q, S_q - m_off);
                    const uint64_t src_off = (static_cast<uint64_t>(m_off) * H + h * D) * 2ULL;
                    const uint64_t row_off = head_kv_off + static_cast<uint64_t>(m_off) * D * 2ULL;

                    st.emit_dma_tensor(make_s2l_2d(tm, D, H, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_k_in + src_off, qk_bf_addr));
                    if (do_k_scale) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, D, qk_f32_addr, qk_bf_addr);
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, D,
                                      qk_f32_addr, qk_f32_addr, f32_bits(cfg.k_scale));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, D, qk_bf_addr, qk_f32_addr);
                    }
                    st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, w_tag_k, w_base_k + row_off));

                    st.emit_dma_tensor(make_s2l_2d(tm, D, H, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_v_in + src_off, qk_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(tm, D, D, DmaFormat::Bf16,
                                                   qk_bf_addr, w_tag_v, w_base_v + row_off));
                }
            }

            // Step B: Double-Buffered Online FlashAttention (FP32 internal accumulator).
            for (uint32_t q_off = 0; q_off < S_q; q_off += B_q) {
                const uint32_t cur_bq = std::min(B_q, S_q - q_off);
                const uint64_t q_in_off = (static_cast<uint64_t>(q_off) * H + h * D) * 2ULL;
                const uint64_t out_off = q_in_off;

                st.emit_dma_tensor(make_s2l_2d(cur_bq, D, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_q + q_in_off, qk_bf_addr));
                if (do_q_scale) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, qk_f32_addr, qk_bf_addr);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, D,
                                  qk_f32_addr, qk_f32_addr, f32_bits(cfg.q_scale));
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, qk_bf_addr, qk_f32_addr);
                }

                auto load_kv_blk = [&](uint32_t blk) {
                    const uint32_t slot = blk & 1u;
                    const uint64_t kv_blk_off = head_kv_off + static_cast<uint64_t>(blk * B_kv) * D * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                   cfg.tag_kv_k, cfg.offset_kv_k + kv_blk_off, k_blk_bf[slot]));
                    st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                   cfg.tag_kv_v, cfg.offset_kv_v + kv_blk_off, v_blk_bf[slot]));
                };

                load_kv_blk(0);

                for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
                    const uint32_t slot = blk & 1u;
                    if (cfg.has_attn_mask) {
                        const uint64_t m_off = cfg.offset_mask +
                            (static_cast<uint64_t>(q_off) * S_pad + static_cast<uint64_t>(blk) * B_kv) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(cur_bq, B_kv, S_pad, DmaFormat::Fp32,
                                                       cfg.tag_mask, m_off, mask_blk_addr));
                    }

                    st.parallel_begin();
                    if (blk + 1 < num_kv_blocks) {
                        load_kv_blk(blk + 1);
                    }

                    st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, B_kv, B_kv, D,
                                         qk_bf_addr, k_blk_bf[slot], s_f32_addr, TiuPrec::Fp32));
                    if (attn_scale != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, B_kv,
                                      s_f32_addr, s_f32_addr, f32_bits(attn_scale));
                    }
                    if (cfg.has_attn_mask) {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                    s_f32_addr, s_f32_addr, mask_blk_addr);
                    } else if (has_tail_pad && blk + 1 == num_kv_blocks) {
                        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                        s_f32_addr, s_f32_addr, tmask_bc_addr);
                    }

                    const uint32_t prev_max = (blk & 1u) ? m_new_addr : m_prev_addr;
                    const uint32_t next_max = (blk & 1u) ? m_prev_addr : m_new_addr;
                    const uint32_t block_max = blk ? m_blk_addr : next_max;
                    emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, B_kv, block_max, s_f32_addr);

                    if (blk == 0) {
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
                        emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1,
                                    next_max, prev_max, m_blk_addr);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1,
                                    alpha_addr, prev_max, next_max);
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
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, pv_bf_addr, o_acc_addr);
                st.emit_dma_tensor(make_l2s_2d(cur_bq, D, H, DmaFormat::Bf16,
                                               pv_bf_addr, cfg.tag_act, cfg.offset_out + out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_gelu_4core(MultiCoreCmdBuffer& cmd_buf, const GeluConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.N == 0 || (cfg.N % 16u) != 0) {
        throw std::invalid_argument("GeluConfig: M > 0 and N must be positive multiple of 16");
    }

    uint32_t core_n_start[kCoreNum]{};
    uint32_t core_n_len[kCoreNum]{};
    split_range_across_cores(cfg.N, num_cores, 16u, core_n_start, core_n_len);

    uint32_t max_n = 0;
    for (uint32_t c = 0; c < num_cores; ++c) max_n = std::max(max_n, core_n_len[c]);
    if (max_n == 0) return 0;

    const uint32_t f32_slots = cfg.gelu_erf ? 6u : 5u;
    auto calc_lmem = [&](uint32_t tm, uint32_t tn) {
        return lmem_tensor_bytes(tm, tn, TiuPrec::Bf16) +
               f32_slots * lmem_tensor_bytes(tm, tn, TiuPrec::Fp32);
    };
    uint32_t tm_cap = std::min<uint32_t>(cfg.M, 32u);
    uint32_t tn_cap = std::min<uint32_t>(max_n, 512u);
    while (tm_cap > 16u && calc_lmem(tm_cap, tn_cap) > kLaneSize) {
        tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    }
    while (tn_cap > 64u && calc_lmem(tm_cap, tn_cap) > kLaneSize) {
        tn_cap = align_up(tn_cap / 2u, 16u);
    }

    const uint32_t bf_sz = lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16);
    const uint32_t f_sz = lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32);
    const uint32_t bf_addr = 0u;
    const uint32_t f0 = bf_addr + bf_sz;
    const uint32_t f1 = f0 + f_sz;
    const uint32_t f2 = f1 + f_sz;
    const uint32_t f3 = f2 + f_sz;
    const uint32_t f4 = f3 + f_sz;
    const uint32_t f5 = f4 + f_sz;
    const uint32_t peak_lmem = f0 + f32_slots * f_sz;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_gelu_4core: LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t n_base = core_n_start[c];
        const uint32_t n_len = core_n_len[c];
        if (n_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_cap) {
            const uint32_t cm = std::min(tm_cap, cfg.M - m0);
            for (uint32_t nl = 0; nl < n_len; nl += tn_cap) {
                const uint32_t cn = std::min(tn_cap, n_len - nl);
                const uint32_t n_abs = n_base + nl;
                const uint64_t off = (static_cast<uint64_t>(m0) * cfg.N + n_abs) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(cm, cn, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_input, cfg.offset_input + off, bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cm, cn, f0, bf_addr);
                if (cfg.gelu_erf) {
                    emit_lmem_fp32_gelu_erf(st, cm, cn, f0, f0, f1, f2, f3, f4, f5);
                } else {
                    emit_lmem_fp32_gelu_tanh(st, cm, cn, f0, f0, f1, f2, f3, f4);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cm, cn, bf_addr, f0);
                st.emit_dma_tensor(make_l2s_2d(cm, cn, cfg.N, DmaFormat::Bf16,
                                               bf_addr, cfg.tag_output, cfg.offset_output + off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 4. Conv1d Weight Packing & Lossless Q5_0 Repacking Helpers
// ============================================================================

std::vector<uint16_t> pack_conv1d_weight_f16_to_bf16(const uint16_t* src_f16,
                                                     uint32_t K_w, uint32_t C_in, uint32_t C_out,
                                                     uint32_t C_in_pad, uint32_t C_out_pad) {
    const uint32_t cin_p = (C_in_pad >= C_in && C_in_pad > 0) ? C_in_pad : align_up(C_in, 16u);
    const uint32_t cout_p = (C_out_pad >= C_out && C_out_pad > 0) ? C_out_pad : align_up(C_out, 16u);
    std::vector<uint16_t> out(static_cast<size_t>(K_w) * cout_p * cin_p, 0u);
    for (uint32_t oc = 0; oc < C_out; ++oc) {
        for (uint32_t ic = 0; ic < C_in; ++ic) {
            const uint16_t* src = src_f16 + (static_cast<size_t>(oc) * C_in + ic) * K_w;
            for (uint32_t k = 0; k < K_w; ++k) {
                const float v = f16_to_f32(src[k]);
                out[(static_cast<size_t>(k) * cout_p + oc) * cin_p + ic] = f32_to_bf16(v);
            }
        }
    }
    return out;
}

std::vector<uint16_t> pack_conv1d_weight_f32_to_bf16(const float* src_f32,
                                                     uint32_t K_w, uint32_t C_in, uint32_t C_out,
                                                     uint32_t C_in_pad, uint32_t C_out_pad) {
    const uint32_t cin_p = (C_in_pad >= C_in && C_in_pad > 0) ? C_in_pad : align_up(C_in, 16u);
    const uint32_t cout_p = (C_out_pad >= C_out && C_out_pad > 0) ? C_out_pad : align_up(C_out, 16u);
    std::vector<uint16_t> out(static_cast<size_t>(K_w) * cout_p * cin_p, 0u);
    for (uint32_t oc = 0; oc < C_out; ++oc) {
        for (uint32_t ic = 0; ic < C_in; ++ic) {
            const float* src = src_f32 + (static_cast<size_t>(oc) * C_in + ic) * K_w;
            for (uint32_t k = 0; k < K_w; ++k) {
                out[(static_cast<size_t>(k) * cout_p + oc) * cin_p + ic] = f32_to_bf16(src[k]);
            }
        }
    }
    return out;
}

std::vector<float> dequantize_q5_0_to_f32(const uint8_t* raw, size_t numel) {
    if ((numel % 32u) != 0) {
        throw std::invalid_argument("dequantize_q5_0_to_f32: numel must be multiple of 32");
    }
    std::vector<float> out(numel, 0.0f);
    const size_t nb = numel / 32u;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 22u;
        const float d = f16_to_f32(read_u16_le(blk));
        const uint32_t qh = read_u32_le(blk + 2);
        const uint8_t* qs = blk + 6;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
            const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
            const int32_t x0 = static_cast<int32_t>((qs[j] & 0x0Fu) | xh0) - 16;
            const int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh1) - 16;
            out[b * 32u + static_cast<size_t>(j)] = static_cast<float>(x0) * d;
            out[b * 32u + static_cast<size_t>(j + 16)] = static_cast<float>(x1) * d;
        }
    }
    return out;
}

void dequantize_q5_0_to_bf16(const uint8_t* raw, size_t numel, uint16_t* dst, float scale) {
    if ((numel % 32u) != 0) {
        throw std::invalid_argument("dequantize_q5_0_to_bf16: numel must be multiple of 32");
    }
    const size_t nb = numel / 32u;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = raw + b * 22u;
        const float d = f16_to_f32(read_u16_le(blk)) * scale;
        const uint32_t qh = read_u32_le(blk + 2);
        const uint8_t* qs = blk + 6;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
            const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
            const int32_t x0 = static_cast<int32_t>((qs[j] & 0x0Fu) | xh0) - 16;
            const int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh1) - 16;
            dst[b * 32u + static_cast<size_t>(j)] = f32_to_bf16(static_cast<float>(x0) * d);
            dst[b * 32u + static_cast<size_t>(j + 16)] = f32_to_bf16(static_cast<float>(x1) * d);
        }
    }
}

Dq2PackedWeight repack_q5_0_to_dq2(const uint8_t* raw, uint32_t N, uint32_t K,
                                   bool compact_w5, bool compact_sym_scale, uint32_t N_pad) {
    if (K == 0 || (K % 32u) != 0) {
        throw std::invalid_argument("repack_q5_0_to_dq2: K must be a positive multiple of 32");
    }
    const uint32_t out_N = (N_pad >= N && N_pad > 0) ? N_pad : N;
    const bool use_w5 = compact_w5 && ((K % 256u) == 0);

    Dq2PackedWeight out;
    out.N = out_N;
    out.K = K;
    out.group_size = 32u;
    out.weight_signed = false;

    if (use_w5) {
        out.weight_bits = 5u;
        const size_t plane0_bytes = static_cast<size_t>(out_N) * (K / 2u);
        const size_t plane1_bytes = static_cast<size_t>(out_N) * (K / 8u);
        out.weights.assign(plane0_bytes + plane1_bytes, 0u);
        out.scale_zp.assign(static_cast<size_t>(out_N) * (K / 32u), 0u);

        uint8_t* p0_base = out.weights.data();
        uint8_t* p1_base = out.weights.data() + plane0_bytes;
        const size_t total_super = (static_cast<size_t>(N) * K) / 256u;

        auto pack_w5_range = [&](size_t sb_begin, size_t sb_end) {
            for (size_t sb = sb_begin; sb < sb_end; ++sb) {
                uint8_t* dst_lo = p0_base + sb * 128u;
                uint8_t* dst_hi = p1_base + sb * 32u;
                uint32_t* dst_q = out.scale_zp.data() + sb * 8u;
                std::memset(dst_hi, 0, 32u);

                // 8 consecutive Q5_0 blocks (32 elems each) -> 1 256-elem W5 split-plane superblock
                for (int g = 0; g < 8; ++g) {
                    const uint8_t* blk = raw + (sb * 8u + static_cast<size_t>(g)) * 22u;
                    const float d = f16_to_f32(read_u16_le(blk));
                    const uint32_t qh = read_u32_le(blk + 2);
                    const uint8_t* qs = blk + 6;
                    dst_q[g] = pack_dq2_scale_zp(f32_to_bf16(d), kSymZpQ5_0);

                    uint8_t lo[32];
                    for (int j = 0; j < 16; ++j) {
                        lo[j] = qs[j] & 0x0Fu;
                        lo[j + 16] = (qs[j] >> 4) & 0x0Fu;
                        if ((qh >> j) & 1u) {
                            dst_hi[j] |= static_cast<uint8_t>(1u << g);
                        }
                        if ((qh >> (j + 16)) & 1u) {
                            dst_hi[j + 16] |= static_cast<uint8_t>(1u << g);
                        }
                    }
                    uint8_t* chunk = dst_lo + (g >> 1) * 32;
                    if ((g & 1) == 0) {
                        for (int l = 0; l < 32; ++l) {
                            chunk[l] = lo[l];
                        }
                    } else {
                        for (int l = 0; l < 32; ++l) {
                            chunk[l] |= static_cast<uint8_t>(lo[l] << 4);
                        }
                    }
                }
            }
        };

        const size_t hw_t = std::max<size_t>(1u, std::min<size_t>(8u, std::thread::hardware_concurrency()));
        if (hw_t > 1u && total_super >= 512u) {
            std::vector<std::thread> workers;
            workers.reserve(hw_t);
            const size_t chunk = (total_super + hw_t - 1u) / hw_t;
            for (size_t t = 0; t < hw_t; ++t) {
                const size_t b0 = t * chunk;
                const size_t b1 = std::min(total_super, b0 + chunk);
                if (b0 < b1) workers.emplace_back(pack_w5_range, b0, b1);
            }
            for (auto& w : workers) w.join();
        } else {
            pack_w5_range(0u, total_super);
        }
        return out;
    }

    // Fallback W8-g32 for K % 256 != 0 (e.g. K=384): still 100% lossless!
    out.weight_bits = 8u;
    out.weights.assign(static_cast<size_t>(out_N) * K, 0u);
    const size_t nb_out = (static_cast<size_t>(out_N) * K) / 32u;
    const size_t nb_in = (static_cast<size_t>(N) * K) / 32u;
    if (compact_sym_scale) {
        out.sym_zp_bf16 = kSymZpQ5_0;
        out.scale_bf16.assign(nb_out, 0u);
    } else {
        out.scale_zp.assign(nb_out, 0u);
    }

    auto pack_w8_range = [&](size_t b_begin, size_t b_end) {
        for (size_t b = b_begin; b < b_end; ++b) {
            const uint8_t* blk = raw + b * 22u;
            const float d = f16_to_f32(read_u16_le(blk));
            const uint16_t d_bf16 = f32_to_bf16(d);
            if (compact_sym_scale) {
                out.scale_bf16[b] = d_bf16;
            } else {
                out.scale_zp[b] = pack_dq2_scale_zp(d_bf16, kSymZpQ5_0);
            }
            const uint32_t qh = read_u32_le(blk + 2);
            const uint8_t* qs = blk + 6;
            uint8_t* dst_w = out.weights.data() + b * 32u;
            for (int j = 0; j < 16; ++j) {
                const uint8_t xh0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
                const uint8_t xh1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                dst_w[j] = static_cast<uint8_t>((qs[j] & 0x0Fu) | xh0);
                dst_w[j + 16] = static_cast<uint8_t>((qs[j] >> 4) | xh1);
            }
        }
    };
    const size_t hw_t8 = std::max<size_t>(1u, std::min<size_t>(8u, std::thread::hardware_concurrency()));
    if (hw_t8 > 1u && nb_in >= 4096u) {
        std::vector<std::thread> workers;
        workers.reserve(hw_t8);
        const size_t chunk = (nb_in + hw_t8 - 1u) / hw_t8;
        for (size_t t = 0; t < hw_t8; ++t) {
            const size_t b0 = t * chunk;
            const size_t b1 = std::min(nb_in, b0 + chunk);
            if (b0 < b1) workers.emplace_back(pack_w8_range, b0, b1);
        }
        for (auto& w : workers) w.join();
    } else {
        pack_w8_range(0u, nb_in);
    }
    return out;
}

// ============================================================================
// 4b. Generic 1/2/4-Core Conformer & Depthwise Conv Primitives
// ============================================================================

namespace {

void emit_audio_conv_act_f32(CoreCmdStream& st, AudioConvAct act,
                             uint32_t c, uint32_t w,
                             uint32_t x_addr, uint32_t out_addr,
                             uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, uint32_t t4) {
    if (act == AudioConvAct::None) {
        if (out_addr != x_addr) {
            ArDesc cp;
            cp.tsk_eu_typ = ArEuType::Copy;
            cp.tsk_opd_num = 1;
            cp.opt_res0_prec = TiuPrec::Fp32;
            cp.opt_opd0_prec = TiuPrec::Fp32;
            cp.res0_n = 1;
            cp.res0_c = static_cast<uint16_t>(c);
            cp.res0_h = 1;
            cp.res0_w = static_cast<uint16_t>(w);
            cp.res0_addr = out_addr;
            cp.opd0_addr = x_addr;
            st.emit_ar(cp);
        }
        return;
    }
    if (act == AudioConvAct::Silu) {
        emit_lmem_fp32_sigmoid(st, c, w, x_addr, t0, t1, t2, t3, t4);
        emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, c, w, out_addr, x_addr, t0);
    } else if (act == AudioConvAct::GeluTanh) {
        emit_lmem_fp32_gelu_tanh(st, c, w, x_addr, out_addr, t0, t1, t2, t3);
    } else if (act == AudioConvAct::GeluErf) {
        emit_lmem_fp32_gelu_erf(st, c, w, x_addr, out_addr, t0, t1, t2, t3, t4);
    } else if (act == AudioConvAct::Relu) {
        emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, c, w, out_addr, x_addr, f32_bits(0.0f));
    }
}

float apply_audio_conv_act_scalar(float y, AudioConvAct act) {
    if (act == AudioConvAct::Silu) {
        return y / (1.0f + std::exp(-y));
    } else if (act == AudioConvAct::GeluTanh) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        return 0.5f * y * (1.0f + std::tanh(kSqrt2OverPi * (y + 0.044715f * y * y * y)));
    } else if (act == AudioConvAct::GeluErf) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        return 0.5f * y * (1.0f + std::erff(y * kInvSqrt2));
    } else if (act == AudioConvAct::Relu) {
        return std::max(0.0f, y);
    }
    return y;
}

} // namespace

Conv2dDwScratchPlan plan_conv2d_dw_scratch(const Conv2dDwConfig& cfg) {
    if (cfg.IH == 0 || cfg.IW == 0 || cfg.C == 0 || (cfg.C % 16u) != 0 ||
        cfg.KH == 0 || cfg.KW == 0 || cfg.stride_h == 0 || cfg.stride_w == 0 ||
        cfg.dil_h == 0 || cfg.dil_w == 0) {
        throw std::invalid_argument("Conv2dDwConfig: invalid dimensions");
    }
    const uint32_t pt = (cfg.pad_top >= 0) ? static_cast<uint32_t>(cfg.pad_top) : cfg.pad_h;
    const uint32_t pb = (cfg.pad_bottom >= 0) ? static_cast<uint32_t>(cfg.pad_bottom) : cfg.pad_h;
    const uint32_t pl = (cfg.pad_left >= 0) ? static_cast<uint32_t>(cfg.pad_left) : cfg.pad_w;
    const uint32_t pr = (cfg.pad_right >= 0) ? static_cast<uint32_t>(cfg.pad_right) : cfg.pad_w;
    const uint32_t eff_kh = (cfg.KH - 1u) * cfg.dil_h + 1u;
    const uint32_t eff_kw = (cfg.KW - 1u) * cfg.dil_w + 1u;
    if (cfg.IH + pt + pb < eff_kh || cfg.IW + pl + pr < eff_kw) {
        throw std::invalid_argument("Conv2dDwConfig: padded input smaller than kernel");
    }
    Conv2dDwScratchPlan sp;
    sp.OH = (cfg.IH + pt + pb - eff_kh) / cfg.stride_h + 1u;
    sp.OW = (cfg.IW + pl + pr - eff_kw) / cfg.stride_w + 1u;
    sp.tile_oh = std::min<uint32_t>(sp.OH, 8u);
    sp.tile_ih_max = (sp.tile_oh - 1u) * cfg.stride_h + (cfg.KH - 1u) * cfg.dil_h + 1u;
    sp.iw_pad = cfg.IW + pl + pr;
    sp.scratch_bytes = align_up(
        static_cast<uint64_t>(sp.tile_ih_max) * sp.iw_pad * cfg.C * sizeof(uint16_t), 4096ULL);
    return sp;
}

uint32_t emit_conv2d_dw_4core(MultiCoreCmdBuffer& cmd_buf, const Conv2dDwConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const auto sp = plan_conv2d_dw_scratch(cfg);

    uint32_t core_c_start[kCoreNum]{};
    uint32_t core_c_len[kCoreNum]{};
    split_range_across_cores(cfg.C, num_cores, 16u, core_c_start, core_c_len);

    uint32_t max_core_c = 0;
    for (uint32_t c = 0; c < num_cores; ++c) max_core_c = std::max(max_core_c, core_c_len[c]);
    if (max_core_c == 0) {
        throw std::invalid_argument("Conv2dDwConfig: empty channel partition");
    }

    const uint32_t tn_max = std::min<uint32_t>(max_core_c, 64u);
    const uint32_t tw_max = std::min<uint32_t>(std::max({sp.OW, sp.iw_pad, cfg.IW}), 64u);
    const uint32_t n_taps = cfg.KH * cfg.KW;
    const bool preload_taps = (n_taps <= 9u);
    const bool has_act = (cfg.post_act != AudioConvAct::None);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tw_max, tn_max, TiuPrec::Bf16));
    const uint32_t x_f32 = alloc(lmem_tensor_bytes(tw_max, tn_max, TiuPrec::Fp32));
    const uint32_t y_f32 = alloc(lmem_tensor_bytes(tw_max, tn_max, TiuPrec::Fp32));
    const uint32_t y_bf = alloc(lmem_tensor_bytes(tw_max, tn_max, TiuPrec::Bf16));
    const uint32_t w0_addr = alloc(lmem_tensor_bytes(1, tn_max, TiuPrec::Fp32));
    std::vector<uint32_t> w_bc_addrs(preload_taps ? n_taps : 1u, 0u);
    for (auto& a : w_bc_addrs) {
        a = alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32));
    }
    const uint32_t bias0_addr = cfg.has_bias ? alloc(lmem_tensor_bytes(1, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t bias_bc_addr = cfg.has_bias ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    uint32_t act_t[5] = {0, 0, 0, 0, 0};
    if (has_act) {
        for (int i = 0; i < 5; ++i) act_t[i] = alloc(lmem_tensor_bytes(tw_max, tn_max, TiuPrec::Fp32));
    }
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_conv2d_dw_4core: LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t c_base = core_c_start[c];
        const uint32_t c_len = core_c_len[c];
        if (c_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t n_loc = 0; n_loc < c_len; n_loc += tn_max) {
            const uint32_t tn = std::min(tn_max, c_len - n_loc);
            const uint32_t n_abs = c_base + n_loc;

            if (cfg.has_bias) {
                st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                               cfg.tag_bias,
                                               cfg.offset_bias + static_cast<uint64_t>(n_abs) * 4ULL,
                                               bias0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, bias_bc_addr, bias0_addr);
            }
            if (preload_taps) {
                for (uint32_t tap = 0; tap < n_taps; ++tap) {
                    const uint64_t w_off = cfg.offset_weight +
                        (static_cast<uint64_t>(tap) * cfg.C + n_abs) * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                                   cfg.tag_weight, w_off, w0_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, tn, w_bc_addrs[tap], w0_addr);
                }
            }

            auto zero_scratch_span = [&](uint32_t sr, uint32_t col_start, uint32_t count) {
                for (uint32_t off = 0; off < count; off += tw_max) {
                    const uint32_t cw = std::min(tw_max, count - off);
                    emit_ar_zero_f32(st, cw, tn / 2u, x_bf);
                    const uint64_t dst_off = cfg.offset_scratch +
                        ((static_cast<uint64_t>(sr) * sp.iw_pad + col_start + off) * cfg.C + n_abs) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(cw, tn, cfg.C, DmaFormat::Bf16,
                                                   x_bf, cfg.tag_scratch, dst_off));
                }
            };

            const uint32_t pt = (cfg.pad_top >= 0) ? static_cast<uint32_t>(cfg.pad_top) : cfg.pad_h;
            const uint32_t pl = (cfg.pad_left >= 0) ? static_cast<uint32_t>(cfg.pad_left) : cfg.pad_w;
            const uint32_t pr = (cfg.pad_right >= 0) ? static_cast<uint32_t>(cfg.pad_right) : cfg.pad_w;
            for (uint32_t oh0 = 0; oh0 < sp.OH; oh0 += sp.tile_oh) {
                const uint32_t cur_oh = std::min(sp.tile_oh, sp.OH - oh0);
                const int64_t ih_base = static_cast<int64_t>(oh0) * cfg.stride_h - static_cast<int64_t>(pt);
                const uint32_t cur_ih_span = (cur_oh - 1u) * cfg.stride_h + (cfg.KH - 1u) * cfg.dil_h + 1u;

                // Stage A: populate padded scratch rows for core's disjoint channel slice [n_abs..n_abs+tn)
                for (uint32_t sr = 0; sr < cur_ih_span; ++sr) {
                    const int64_t ih = ih_base + static_cast<int64_t>(sr);
                    if (ih < 0 || ih >= static_cast<int64_t>(cfg.IH)) {
                        zero_scratch_span(sr, 0u, sp.iw_pad);
                    } else {
                        if (pl > 0) zero_scratch_span(sr, 0u, pl);
                        for (uint32_t iw0 = 0; iw0 < cfg.IW; iw0 += tw_max) {
                            const uint32_t cw = std::min(tw_max, cfg.IW - iw0);
                            const uint64_t src_off = cfg.offset_in +
                                ((static_cast<uint64_t>(ih) * cfg.IW + iw0) * cfg.C + n_abs) * 2ULL;
                            const uint64_t dst_off = cfg.offset_scratch +
                                ((static_cast<uint64_t>(sr) * sp.iw_pad + pl + iw0) * cfg.C + n_abs) * 2ULL;
                            st.emit_dma_tensor(make_s2l_2d(cw, tn, cfg.C, DmaFormat::Bf16,
                                                           cfg.tag_in, src_off, x_bf));
                            st.emit_dma_tensor(make_l2s_2d(cw, tn, cfg.C, DmaFormat::Bf16,
                                                           x_bf, cfg.tag_scratch, dst_off));
                        }
                        if (pr > 0) zero_scratch_span(sr, pl + cfg.IW, pr);
                    }
                }

                // Stage B: depthwise 2D accumulate over KH x KW taps
                for (uint32_t oh_loc = 0; oh_loc < cur_oh; ++oh_loc) {
                    const uint32_t oh = oh0 + oh_loc;
                    for (uint32_t ow0 = 0; ow0 < sp.OW; ow0 += tw_max) {
                        const uint32_t cw = std::min(tw_max, sp.OW - ow0);
                        for (uint32_t ky = 0; ky < cfg.KH; ++ky) {
                            const uint32_t sr = oh_loc * cfg.stride_h + ky * cfg.dil_h;
                            for (uint32_t kx = 0; kx < cfg.KW; ++kx) {
                                const uint32_t tap = ky * cfg.KW + kx;
                                const uint32_t sc = ow0 * cfg.stride_w + kx * cfg.dil_w;
                                uint32_t w_bc = w_bc_addrs[0];
                                if (preload_taps) {
                                    w_bc = w_bc_addrs[tap];
                                } else {
                                    const uint64_t w_off = cfg.offset_weight +
                                        (static_cast<uint64_t>(tap) * cfg.C + n_abs) * 4ULL;
                                    st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                                                   cfg.tag_weight, w_off, w0_addr));
                                    emit_lane_bcast(st, TiuPrec::Fp32, tn, w_bc, w0_addr);
                                }
                                const uint64_t x_off = cfg.offset_scratch +
                                    ((static_cast<uint64_t>(sr) * sp.iw_pad + sc) * cfg.C + n_abs) * 2ULL;
                                st.emit_dma_tensor(make_s2l_2d(cw, tn, cfg.stride_w * cfg.C, DmaFormat::Bf16,
                                                               cfg.tag_scratch, x_off, x_bf));
                                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cw, tn, x_f32, x_bf);
                                if (tap == 0) {
                                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, cw, tn,
                                                    y_f32, x_f32, w_bc);
                                } else {
                                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, cw, tn,
                                                    x_f32, x_f32, w_bc);
                                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cw, tn,
                                                y_f32, y_f32, x_f32);
                                }
                            }
                        }

                        if (cfg.has_bias) {
                            emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cw, tn,
                                            y_f32, y_f32, bias_bc_addr);
                        }
                        if (has_act) {
                            emit_audio_conv_act_f32(st, cfg.post_act, cw, tn,
                                                    y_f32, y_f32, act_t[0], act_t[1], act_t[2], act_t[3], act_t[4]);
                        }
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cw, tn, y_bf, y_f32);
                        const uint64_t out_off = cfg.offset_out +
                            ((static_cast<uint64_t>(oh) * sp.OW + ow0) * cfg.C + n_abs) * 2ULL;
                        st.emit_dma_tensor(make_l2s_2d(cw, tn, cfg.C, DmaFormat::Bf16,
                                                       y_bf, cfg.tag_out, out_off));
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

uint64_t plan_conformer_dw_conv_scratch(const ConformerDwConvConfig& cfg) {
    if (cfg.S == 0 || cfg.C == 0 || (cfg.C % 16u) != 0 || cfg.kernel_size == 0 ||
        cfg.pad_left + cfg.pad_right < cfg.kernel_size - 1u) {
        throw std::invalid_argument("ConformerDwConvConfig: invalid dimensions");
    }
    const uint64_t s_pad = static_cast<uint64_t>(cfg.pad_left) + cfg.S + cfg.pad_right;
    return align_up(s_pad * cfg.C * sizeof(uint16_t), 4096ULL);
}

uint32_t emit_conformer_dw_conv_4core(MultiCoreCmdBuffer& cmd_buf, const ConformerDwConvConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    (void)plan_conformer_dw_conv_scratch(cfg);

    uint32_t core_c_start[kCoreNum]{};
    uint32_t core_c_len[kCoreNum]{};
    split_range_across_cores(cfg.C, num_cores, 16u, core_c_start, core_c_len);

    uint32_t max_core_c = 0;
    for (uint32_t c = 0; c < num_cores; ++c) max_core_c = std::max(max_core_c, core_c_len[c]);
    if (max_core_c == 0) {
        throw std::invalid_argument("ConformerDwConvConfig: empty channel partition");
    }

    const uint32_t tn_max = std::min<uint32_t>(max_core_c, 64u);
    const uint32_t tm_max = std::min<uint32_t>(std::max({cfg.S, cfg.pad_left, cfg.pad_right, 1u}), 64u);
    const bool preload_k = (cfg.kernel_size <= 16u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Bf16));
    const uint32_t x_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t y_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t y_bf = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Bf16));
    uint32_t tmp[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) tmp[i] = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t v0_addr = alloc(lmem_tensor_bytes(1, tn_max, TiuPrec::Fp32));
    std::vector<uint32_t> w_bc_addrs(preload_k ? cfg.kernel_size : 1u, 0u);
    for (auto& a : w_bc_addrs) a = alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32));
    const uint32_t dw_b_bc = cfg.has_dw_bias ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t nw_bc = cfg.has_affine ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t nb_bc = cfg.has_affine ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t rmask_f32 = cfg.has_row_mask ? alloc(lmem_tensor_bytes(tm_max, 1, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_conformer_dw_conv_4core: LMEM exceeds 256 KiB/lane");
    }

    const uint32_t in_stride = cfg.fused_glu_sigmoid ? (2u * cfg.C) : cfg.C;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t c_base = core_c_start[c];
        const uint32_t c_len = core_c_len[c];
        if (c_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t n_loc = 0; n_loc < c_len; n_loc += tn_max) {
            const uint32_t tn = std::min(tn_max, c_len - n_loc);
            const uint32_t n_abs = c_base + n_loc;

            auto zero_rows = [&](uint32_t row_start, uint32_t n_rows) {
                for (uint32_t r = 0; r < n_rows; r += tm_max) {
                    const uint32_t cr = std::min(tm_max, n_rows - r);
                    emit_ar_zero_f32(st, cr, tn / 2u, x_bf);
                    const uint64_t dst_off = cfg.offset_scratch +
                        (static_cast<uint64_t>(row_start + r) * cfg.C + n_abs) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(cr, tn, cfg.C, DmaFormat::Bf16,
                                                   x_bf, cfg.tag_scratch, dst_off));
                }
            };

            // Stage 1: left-context (streaming state or zero-pad) + optional Split-GLU(sigmoid) into scratch
            if (cfg.pad_left > 0) {
                if (cfg.has_left_state) {
                    for (uint32_t r = 0; r < cfg.pad_left; r += tm_max) {
                        const uint32_t cr = std::min(tm_max, cfg.pad_left - r);
                        const uint64_t src_off = cfg.offset_state_in +
                            (static_cast<uint64_t>(r) * cfg.C + n_abs) * 2ULL;
                        const uint64_t dst_off = cfg.offset_scratch +
                            (static_cast<uint64_t>(r) * cfg.C + n_abs) * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(cr, tn, cfg.C, DmaFormat::Bf16,
                                                       cfg.tag_state_in, src_off, x_bf));
                        st.emit_dma_tensor(make_l2s_2d(cr, tn, cfg.C, DmaFormat::Bf16,
                                                       x_bf, cfg.tag_scratch, dst_off));
                    }
                } else {
                    zero_rows(0u, cfg.pad_left);
                }
            }
            for (uint32_t t0 = 0; t0 < cfg.S; t0 += tm_max) {
                const uint32_t ct = std::min(tm_max, cfg.S - t0);
                const uint64_t dst_off = cfg.offset_scratch +
                    (static_cast<uint64_t>(cfg.pad_left + t0) * cfg.C + n_abs) * 2ULL;
                if (cfg.fused_glu_sigmoid) {
                    const uint64_t val_off = cfg.offset_in +
                        (static_cast<uint64_t>(t0) * in_stride + n_abs) * 2ULL;
                    const uint64_t gate_off = cfg.offset_in +
                        (static_cast<uint64_t>(t0) * in_stride + cfg.C + n_abs) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(ct, tn, in_stride, DmaFormat::Bf16,
                                                   cfg.tag_in, gate_off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ct, tn, x_f32, x_bf);
                    emit_lmem_fp32_sigmoid(st, ct, tn, x_f32, tmp[0], tmp[1], tmp[2], tmp[3], tmp[4]);
                    st.emit_dma_tensor(make_s2l_2d(ct, tn, in_stride, DmaFormat::Bf16,
                                                   cfg.tag_in, val_off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ct, tn, y_f32, x_bf);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, ct, tn, y_f32, y_f32, tmp[0]);
                    if (cfg.has_row_mask) {
                        st.emit_dma_tensor(make_s2l_2d(ct, 1, 1, DmaFormat::Fp32,
                                                       cfg.tag_row_mask,
                                                       cfg.offset_row_mask + static_cast<uint64_t>(t0) * 4ULL,
                                                       rmask_f32));
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, ct, tn, y_f32, y_f32, rmask_f32);
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, ct, tn, y_bf, y_f32);
                    st.emit_dma_tensor(make_l2s_2d(ct, tn, cfg.C, DmaFormat::Bf16,
                                                   y_bf, cfg.tag_scratch, dst_off));
                } else {
                    const uint64_t src_off = cfg.offset_in +
                        (static_cast<uint64_t>(t0) * in_stride + n_abs) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(ct, tn, in_stride, DmaFormat::Bf16,
                                                   cfg.tag_in, src_off, x_bf));
                    if (cfg.has_row_mask) {
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ct, tn, y_f32, x_bf);
                        st.emit_dma_tensor(make_s2l_2d(ct, 1, 1, DmaFormat::Fp32,
                                                       cfg.tag_row_mask,
                                                       cfg.offset_row_mask + static_cast<uint64_t>(t0) * 4ULL,
                                                       rmask_f32));
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, ct, tn, y_f32, y_f32, rmask_f32);
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, ct, tn, x_bf, y_f32);
                    }
                    st.emit_dma_tensor(make_l2s_2d(ct, tn, cfg.C, DmaFormat::Bf16,
                                                   x_bf, cfg.tag_scratch, dst_off));
                }
            }
            if (cfg.write_left_state && cfg.pad_left > 0) {
                for (uint32_t r = 0; r < cfg.pad_left; r += tm_max) {
                    const uint32_t cr = std::min(tm_max, cfg.pad_left - r);
                    const uint64_t src_off = cfg.offset_scratch +
                        (static_cast<uint64_t>(cfg.S + r) * cfg.C + n_abs) * 2ULL;
                    const uint64_t dst_off = cfg.offset_state_out +
                        (static_cast<uint64_t>(r) * cfg.C + n_abs) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(cr, tn, cfg.C, DmaFormat::Bf16,
                                                   cfg.tag_scratch, src_off, x_bf));
                    st.emit_dma_tensor(make_l2s_2d(cr, tn, cfg.C, DmaFormat::Bf16,
                                                   x_bf, cfg.tag_state_out, dst_off));
                }
            }
            if (cfg.pad_right > 0) zero_rows(cfg.pad_left + cfg.S, cfg.pad_right);

            // Stage 2: pre-load channel-wise params & depthwise taps for [n_abs..n_abs+tn)
            if (cfg.has_dw_bias) {
                st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                               cfg.tag_params,
                                               cfg.offset_dw_b + static_cast<uint64_t>(n_abs) * 4ULL,
                                               v0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, dw_b_bc, v0_addr);
            }
            if (cfg.has_affine) {
                st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                               cfg.tag_params,
                                               cfg.offset_norm_w + static_cast<uint64_t>(n_abs) * 4ULL,
                                               v0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, nw_bc, v0_addr);
                st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                               cfg.tag_params,
                                               cfg.offset_norm_b + static_cast<uint64_t>(n_abs) * 4ULL,
                                               v0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, nb_bc, v0_addr);
            }
            if (preload_k) {
                for (uint32_t k = 0; k < cfg.kernel_size; ++k) {
                    const uint64_t w_off = cfg.offset_dw_w +
                        (static_cast<uint64_t>(k) * cfg.C + n_abs) * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                                   cfg.tag_dw_w, w_off, v0_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, tn, w_bc_addrs[k], v0_addr);
                }
            }

            // Stage 3: depthwise 1D convolution + bias + affine + activation
            for (uint32_t t0 = 0; t0 < cfg.S; t0 += tm_max) {
                const uint32_t ct = std::min(tm_max, cfg.S - t0);
                for (uint32_t k = 0; k < cfg.kernel_size; ++k) {
                    uint32_t w_bc = w_bc_addrs[0];
                    if (preload_k) {
                        w_bc = w_bc_addrs[k];
                    } else {
                        const uint64_t w_off = cfg.offset_dw_w +
                            (static_cast<uint64_t>(k) * cfg.C + n_abs) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.C, DmaFormat::Fp32,
                                                       cfg.tag_dw_w, w_off, v0_addr));
                        emit_lane_bcast(st, TiuPrec::Fp32, tn, w_bc, v0_addr);
                    }
                    const uint64_t x_off = cfg.offset_scratch +
                        (static_cast<uint64_t>(t0 + k) * cfg.C + n_abs) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(ct, tn, cfg.C, DmaFormat::Bf16,
                                                   cfg.tag_scratch, x_off, x_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ct, tn, x_f32, x_bf);
                    if (k == 0) {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, ct, tn, y_f32, x_f32, w_bc);
                    } else {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, ct, tn, x_f32, x_f32, w_bc);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, ct, tn, y_f32, y_f32, x_f32);
                    }
                }
                if (cfg.has_dw_bias) {
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, ct, tn, y_f32, y_f32, dw_b_bc);
                }
                if (cfg.has_affine) {
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, ct, tn, y_f32, y_f32, nw_bc);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, ct, tn, y_f32, y_f32, nb_bc);
                }
                if (cfg.post_act != AudioConvAct::None) {
                    emit_audio_conv_act_f32(st, cfg.post_act, ct, tn,
                                            y_f32, y_f32, tmp[0], tmp[1], tmp[2], tmp[3], tmp[4]);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, ct, tn, y_bf, y_f32);
                const uint64_t out_off = cfg.offset_out +
                    (static_cast<uint64_t>(t0) * cfg.C + n_abs) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(ct, tn, cfg.C, DmaFormat::Bf16,
                                               y_bf, cfg.tag_out, out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint64_t plan_chunked_local_rpe_attn_kv_bytes(uint32_t S_pos, uint32_t n_heads, uint32_t head_dim,
                                              uint32_t chunk_size, uint32_t max_past) {
    if (S_pos == 0 || n_heads == 0 || head_dim == 0 || (head_dim % 8u) != 0 ||
        chunk_size == 0 || max_past == 0) {
        throw std::invalid_argument("ChunkedLocalRpeAttnConfig: invalid dimensions");
    }
    const uint32_t B = div_up(S_pos, chunk_size);
    const uint64_t head_rows = static_cast<uint64_t>(B) * chunk_size + max_past;
    return align_up(static_cast<uint64_t>(n_heads) * head_rows * head_dim * sizeof(uint16_t), 4096ULL);
}

uint32_t emit_chunked_local_rpe_attn_4core(MultiCoreCmdBuffer& cmd_buf,
                                           const ChunkedLocalRpeAttnConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    (void)plan_chunked_local_rpe_attn_kv_bytes(cfg.S_pos, cfg.n_heads, cfg.head_dim,
                                               cfg.chunk_size, cfg.max_past);

    const uint32_t S_pos = cfg.S_pos;
    const uint32_t n_heads = cfg.n_heads;
    const uint32_t D = cfg.head_dim;
    const uint32_t H = n_heads * D;
    const uint32_t C = cfg.chunk_size;
    const uint32_t P = cfg.max_past;
    const uint32_t S_ctx = C + P;
    const uint32_t R = P + 1u;
    const uint32_t B = div_up(S_pos, C);
    const uint32_t head_rows = B * C + P;
    const uint64_t head_stride_bytes = static_cast<uint64_t>(head_rows) * D * 2ULL;

    const uint32_t prep_tile = std::min<uint32_t>(std::max({S_pos, P, 1u}), 64u);
    const uint32_t scores_c_str = align_up(S_ctx, kEuBytes / 4u);
    const uint32_t bd_c_str = align_up(R, kEuBytes / 4u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t qds0_addr = cfg.has_q_dim_scale ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t qds_bc_addr = cfg.has_q_dim_scale ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t kds0_addr = cfg.has_k_dim_scale ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t kds_bc_addr = cfg.has_k_dim_scale ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;

    const uint32_t prep_bf_addr = alloc(lmem_tensor_bytes(prep_tile, D, TiuPrec::Bf16));
    const uint32_t prep_f32_addr = alloc(lmem_tensor_bytes(prep_tile, D, TiuPrec::Fp32));
    const uint32_t p_rel_bf_addr = cfg.has_rpe ? alloc(lmem_tensor_bytes(R, D, TiuPrec::Bf16)) : 0u;

    const uint32_t q_blk_bf_addr = alloc(lmem_tensor_bytes(C, D, TiuPrec::Bf16));
    const uint32_t q_blk_f32_addr = alloc(lmem_tensor_bytes(C, D, TiuPrec::Fp32));
    const uint32_t k_blk_bf_addr = alloc(lmem_tensor_bytes(S_ctx, D, TiuPrec::Bf16));
    const uint32_t v_blk_bf_addr = alloc(lmem_tensor_bytes(S_ctx, D, TiuPrec::Bf16));

    const uint32_t scores_f32_addr = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Fp32));
    const uint32_t bd_raw_f32_addr = cfg.has_rpe ? alloc(lmem_tensor_bytes(C, R, TiuPrec::Fp32)) : 0u;
    const uint32_t mask_f32_addr = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Fp32));
    const uint32_t p_bf_addr = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Bf16));
    const uint32_t sc_t0 = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Fp32));
    const uint32_t sc_t1 = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Fp32));
    const uint32_t sc_t2 = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Fp32));
    const uint32_t sc_t3 = alloc(lmem_tensor_bytes(C, S_ctx, TiuPrec::Fp32));

    const uint32_t col_sz = lmem_tensor_bytes(C, 1, TiuPrec::Fp32);
    const uint32_t row_max_addr = alloc(col_sz);
    const uint32_t row_sum_addr = alloc(col_sz);
    const uint32_t row_rcp_addr = alloc(col_sz);

    const uint32_t o_f32_addr = alloc(lmem_tensor_bytes(C, D, TiuPrec::Fp32));
    const uint32_t o_bf_addr = alloc(lmem_tensor_bytes(C, D, TiuPrec::Bf16));

    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_chunked_local_rpe_attn_4core: LMEM exceeds 256 KiB/lane");
    }

    const bool do_q_scale = (cfg.q_scale != 1.0f);
    const bool do_k_scale = (cfg.k_scale != 1.0f);

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t h_begin = (n_heads * c) / num_cores;
        const uint32_t h_end = (n_heads * (c + 1u)) / num_cores;
        if (h_begin >= h_end) continue;
        auto& st = cmd_buf.core(c);

        if (cfg.has_q_dim_scale) {
            st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_q_dim_scale, qds0_addr));
            if (do_q_scale) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, D,
                              qds0_addr, qds0_addr, f32_bits(cfg.q_scale));
            }
            emit_lane_bcast(st, TiuPrec::Fp32, D, qds_bc_addr, qds0_addr);
        }
        if (cfg.has_k_dim_scale) {
            st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32,
                                           cfg.tag_weights, cfg.offset_k_dim_scale, kds0_addr));
            if (do_k_scale) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1, D,
                              kds0_addr, kds0_addr, f32_bits(cfg.k_scale));
            }
            emit_lane_bcast(st, TiuPrec::Fp32, D, kds_bc_addr, kds0_addr);
        }

        for (uint32_t h = h_begin; h < h_end; ++h) {
            const uint64_t h_base = static_cast<uint64_t>(h) * head_stride_bytes;

            // Step A: Build head-major K/V windows [0..P) = state_in, [P..P+S_pos) = scaled K / V,
            //         [P+S_pos..B*C+P) = 0; and save [S_pos..S_pos+P) to state_out_{k,v}.
            if (cfg.has_kv_state) {
                for (uint32_t r = 0; r < P; r += prep_tile) {
                    const uint32_t cr = std::min(prep_tile, P - r);
                    const uint64_t s_off = (static_cast<uint64_t>(r) * H + h * D) * 2ULL;
                    const uint64_t d_off = h_base + static_cast<uint64_t>(r) * D * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(cr, D, H, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_state_in_k + s_off, prep_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_k_hm + d_off));
                    st.emit_dma_tensor(make_s2l_2d(cr, D, H, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_state_in_v + s_off, prep_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_v_hm + d_off));
                }
            } else {
                for (uint32_t r = 0; r < P; r += prep_tile) {
                    const uint32_t cr = std::min(prep_tile, P - r);
                    const uint64_t d_off = h_base + static_cast<uint64_t>(r) * D * 2ULL;
                    emit_ar_zero_f32(st, cr, D / 2u, prep_bf_addr);
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_k_hm + d_off));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_v_hm + d_off));
                }
            }

            for (uint32_t t0 = 0; t0 < S_pos; t0 += prep_tile) {
                const uint32_t ct = std::min(prep_tile, S_pos - t0);
                const uint64_t src_off = (static_cast<uint64_t>(t0) * H + h * D) * 2ULL;
                const uint64_t dst_off = h_base + static_cast<uint64_t>(P + t0) * D * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(ct, D, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_k + src_off, prep_bf_addr));
                if (cfg.has_k_dim_scale || do_k_scale) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, ct, D, prep_f32_addr, prep_bf_addr);
                    if (cfg.has_k_dim_scale) {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, ct, D,
                                        prep_f32_addr, prep_f32_addr, kds_bc_addr);
                    } else {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, ct, D,
                                      prep_f32_addr, prep_f32_addr, f32_bits(cfg.k_scale));
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, ct, D, prep_bf_addr, prep_f32_addr);
                }
                st.emit_dma_tensor(make_l2s_2d(ct, D, D, DmaFormat::Bf16,
                                               prep_bf_addr, cfg.tag_act, cfg.offset_k_hm + dst_off));

                st.emit_dma_tensor(make_s2l_2d(ct, D, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_v + src_off, prep_bf_addr));
                st.emit_dma_tensor(make_l2s_2d(ct, D, D, DmaFormat::Bf16,
                                               prep_bf_addr, cfg.tag_act, cfg.offset_v_hm + dst_off));
            }

            if (cfg.has_kv_state) {
                for (uint32_t r = 0; r < P; r += prep_tile) {
                    const uint32_t cr = std::min(prep_tile, P - r);
                    const uint64_t s_off = h_base + static_cast<uint64_t>(S_pos + r) * D * 2ULL;
                    const uint64_t d_off = (static_cast<uint64_t>(r) * H + h * D) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_k_hm + s_off, prep_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, H, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_state_out_k + d_off));
                    st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_v_hm + s_off, prep_bf_addr));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, H, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_state_out_v + d_off));
                }
            }

            if (P + S_pos < head_rows) {
                const uint32_t tail = head_rows - (P + S_pos);
                for (uint32_t r = 0; r < tail; r += prep_tile) {
                    const uint32_t cr = std::min(prep_tile, tail - r);
                    const uint64_t d_off = h_base + static_cast<uint64_t>(P + S_pos + r) * D * 2ULL;
                    emit_ar_zero_f32(st, cr, D / 2u, prep_bf_addr);
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_k_hm + d_off));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   prep_bf_addr, cfg.tag_act, cfg.offset_v_hm + d_off));
                }
            }

            // Step B: Preload projected RPE [R, D] for head h into LMEM (resident across all B blocks)
            if (cfg.has_rpe) {
                st.emit_dma_tensor(make_s2l_2d(R, D, H, DmaFormat::Bf16,
                                               cfg.tag_act,
                                               cfg.offset_p_rel + static_cast<uint64_t>(h * D) * 2ULL,
                                               p_rel_bf_addr));
            }

            // Step C: Chunked Local Attention over blocks b = 0..B-1
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t q_start = b * C;
                const uint32_t cur_c = std::min(C, S_pos - q_start);
                const uint64_t q_off = (static_cast<uint64_t>(q_start) * H + h * D) * 2ULL;
                const uint64_t kv_off = h_base + static_cast<uint64_t>(b * C) * D * 2ULL;
                const uint64_t mask_off = cfg.offset_kq_mask +
                    static_cast<uint64_t>(b) * C * S_ctx * 4ULL;

                st.emit_dma_tensor(make_s2l_2d(cur_c, D, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_q + q_off, q_blk_bf_addr));
                if (cfg.has_q_dim_scale || do_q_scale) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_c, D, q_blk_f32_addr, q_blk_bf_addr);
                    if (cfg.has_q_dim_scale) {
                        emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, cur_c, D,
                                        q_blk_f32_addr, q_blk_f32_addr, qds_bc_addr);
                    } else {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_c, D,
                                      q_blk_f32_addr, q_blk_f32_addr, f32_bits(cfg.q_scale));
                    }
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_c, D, q_blk_bf_addr, q_blk_f32_addr);
                }

                st.emit_dma_tensor(make_s2l_2d(S_ctx, D, D, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_k_hm + kv_off, k_blk_bf_addr));
                st.emit_dma_tensor(make_s2l_2d(S_ctx, D, D, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_v_hm + kv_off, v_blk_bf_addr));
                st.emit_dma_tensor(make_s2l_2d(cur_c, S_ctx, S_ctx, DmaFormat::Fp32,
                                               cfg.tag_dynamic, mask_off, mask_f32_addr));

                // Content scores: Q_blk [cur_c, D] @ K_blk [S_ctx, D]^T -> [cur_c, S_ctx] FP32
                st.emit_mm2(make_mm2(Mm2EuType::NT, cur_c, S_ctx, S_ctx, D,
                                     q_blk_bf_addr, k_blk_bf_addr, scores_f32_addr, TiuPrec::Fp32));

                if (cfg.has_rpe) {
                    // RPE scores: Q_blk [cur_c, D] @ P_rel [R, D]^T -> [cur_c, R] FP32
                    st.emit_mm2(make_mm2(Mm2EuType::NT, cur_c, R, R, D,
                                         q_blk_bf_addr, p_rel_bf_addr, bd_raw_f32_addr, TiuPrec::Fp32));
                    // Exact blocked relative shift: scores[row, row .. row + R - 1] += bd_raw[row, 0 .. R - 1]
                    for (uint32_t row = 0; row < cur_c; ++row) {
                        const uint32_t lane = row % kNpuNum;
                        const uint32_t c_blk = row / kNpuNum;
                        const uint32_t sc_addr = scores_f32_addr + lane * kLaneSize +
                                                 (c_blk * scores_c_str + row) * 4u;
                        const uint32_t bd_addr = bd_raw_f32_addr + lane * kLaneSize +
                                                 (c_blk * bd_c_str) * 4u;
                        ArDesc add;
                        add.tsk_eu_typ = ArEuType::Add;
                        add.tsk_opd_num = 2;
                        add.opt_res0_prec = TiuPrec::Fp32;
                        add.opt_opd0_prec = TiuPrec::Fp32;
                        add.opt_opd1_prec = TiuPrec::Fp32;
                        add.short_res0_str = ShortStride::UserStride;
                        add.short_opd0_str = ShortStride::UserStride;
                        add.short_opd1_str = ShortStride::UserStride;
                        add.res0_n = 1; add.res0_c = 1; add.res0_h = 1;
                        add.res0_w = static_cast<uint16_t>(R);
                        add.res0_w_str = 1;
                        add.opd0_w_str = 1;
                        add.opd1_w_str = 1;
                        add.res0_addr = sc_addr;
                        add.opd0_addr = sc_addr;
                        add.opd1_addr = bd_addr;
                        st.emit_ar(add);
                    }
                }

                if (cfg.softcap > 0.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_c, S_ctx,
                                  scores_f32_addr, scores_f32_addr, f32_bits(1.0f / cfg.softcap));
                    emit_lmem_fp32_tanh(st, cur_c, S_ctx, scores_f32_addr, scores_f32_addr,
                                        sc_t0, sc_t1, sc_t2, sc_t3);
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_c, S_ctx,
                                  scores_f32_addr, scores_f32_addr, f32_bits(cfg.softcap));
                }

                // Add blocked attention mask & compute exact FP32 Softmax
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_c, S_ctx,
                            scores_f32_addr, scores_f32_addr, mask_f32_addr);
                emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_c, S_ctx,
                              row_max_addr, scores_f32_addr);
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_c, S_ctx,
                                scores_f32_addr, scores_f32_addr, row_max_addr);
                emit_lmem_fp32_exp(st, cur_c, S_ctx, scores_f32_addr, p_f32_addr,
                                   sc_t0, sc_t1, sc_t2);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_c, S_ctx,
                              row_sum_addr, p_f32_addr);
                emit_rcp_pos_fp32(st, cur_c, 1, row_rcp_addr, row_sum_addr);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_c, S_ctx,
                                p_f32_addr, p_f32_addr, row_rcp_addr);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_c, S_ctx, p_bf_addr, p_f32_addr);

                // P [cur_c, S_ctx] @ V [S_ctx, D] -> O [cur_c, D]
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_c, D, S_ctx, D,
                                     p_bf_addr, v_blk_bf_addr, o_f32_addr, TiuPrec::Fp32));
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_c, D, o_bf_addr, o_f32_addr);
                st.emit_dma_tensor(make_l2s_2d(cur_c, D, H, DmaFormat::Bf16,
                                               o_bf_addr, cfg.tag_act, cfg.offset_out + q_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_scaled_residual_add_4core(MultiCoreCmdBuffer& cmd_buf, const ScaledResidualAddConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.N == 0 || (cfg.N % 16u) != 0) {
        throw std::invalid_argument("ScaledResidualAddConfig: invalid dimensions");
    }

    uint32_t core_n_start[kCoreNum]{};
    uint32_t core_n_len[kCoreNum]{};
    split_range_across_cores(cfg.N, num_cores, 16u, core_n_start, core_n_len);

    uint32_t max_core_n = 0;
    for (uint32_t c = 0; c < num_cores; ++c) max_core_n = std::max(max_core_n, core_n_len[c]);
    if (max_core_n == 0) {
        throw std::invalid_argument("ScaledResidualAddConfig: empty channel partition");
    }

    const uint32_t tn_max = std::min<uint32_t>(max_core_n, 128u);
    const uint32_t tm_max = std::min<uint32_t>(cfg.M, 64u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_bf = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Bf16));
    const uint32_t b_bf = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Bf16));
    const uint32_t a_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t b_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_scaled_residual_add_4core: LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t n_base = core_n_start[c];
        const uint32_t n_len = core_n_len[c];
        if (n_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t n_loc = 0; n_loc < n_len; n_loc += tn_max) {
            const uint32_t tn = std::min(tn_max, n_len - n_loc);
            const uint32_t n_abs = n_base + n_loc;
            for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_max) {
                const uint32_t cm = std::min(tm_max, cfg.M - m0);
                const uint64_t elem_off = (static_cast<uint64_t>(m0) * cfg.N + n_abs) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cm, tn, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_a, cfg.offset_a + elem_off, a_bf));
                st.emit_dma_tensor(make_s2l_2d(cm, tn, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_b, cfg.offset_b + elem_off, b_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cm, tn, a_f32, a_bf);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cm, tn, b_f32, b_bf);
                if (cfg.scale_a != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cm, tn,
                                  a_f32, a_f32, f32_bits(cfg.scale_a));
                }
                if (cfg.scale_b != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cm, tn,
                                  b_f32, b_f32, f32_bits(cfg.scale_b));
                }
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cm, tn, a_f32, a_f32, b_f32);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cm, tn, a_bf, a_f32);
                st.emit_dma_tensor(make_l2s_2d(cm, tn, cfg.N, DmaFormat::Bf16,
                                               a_bf, cfg.tag_out, cfg.offset_out + elem_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_permute_chw_to_hcw_4core(MultiCoreCmdBuffer& cmd_buf, const PermuteChwToHcwConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.C == 0 || cfg.H == 0 || cfg.W == 0) {
        throw std::invalid_argument("PermuteChwToHcwConfig: invalid dimensions");
    }

    uint32_t th_max = std::min<uint32_t>(cfg.H, 64u);
    while (th_max > 1u && lmem_tensor_bytes(th_max, cfg.W, TiuPrec::Bf16) > kLaneSize) {
        th_max = std::max<uint32_t>(1u, th_max / 2u);
    }
    const uint32_t peak_lmem = lmem_tensor_bytes(th_max, cfg.W, TiuPrec::Bf16);
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_permute_chw_to_hcw_4core: LMEM exceeds 256 KiB/lane");
    }

    uint32_t core_c_start[kCoreNum]{};
    uint32_t core_c_len[kCoreNum]{};
    split_range_across_cores(cfg.C, num_cores, 1u, core_c_start, core_c_len);

    const uint32_t out_stride = cfg.C * cfg.W;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t c0 = core_c_start[c];
        const uint32_t cl = core_c_len[c];
        if (cl == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t ci = c0; ci < c0 + cl; ++ci) {
            for (uint32_t h0 = 0; h0 < cfg.H; h0 += th_max) {
                const uint32_t ch = std::min(th_max, cfg.H - h0);
                const uint64_t src_off = cfg.offset_in +
                    (static_cast<uint64_t>(ci) * cfg.H + h0) * cfg.W * 2ULL;
                const uint64_t dst_off = cfg.offset_out +
                    (static_cast<uint64_t>(h0) * out_stride + static_cast<uint64_t>(ci) * cfg.W) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(ch, cfg.W, cfg.W, DmaFormat::Bf16,
                                               cfg.tag_in, src_off, 0u));
                st.emit_dma_tensor(make_l2s_2d(ch, cfg.W, out_stride, DmaFormat::Bf16,
                                               0u, cfg.tag_out, dst_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_row_scale_mask_4core(MultiCoreCmdBuffer& cmd_buf, const RowScaleMaskConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.rows == 0 || cfg.cols == 0 || (cfg.cols % 16u) != 0) {
        throw std::invalid_argument("RowScaleMaskConfig: rows > 0 and cols must be multiple of 16");
    }

    uint32_t core_c_start[kCoreNum]{};
    uint32_t core_c_len[kCoreNum]{};
    split_range_across_cores(cfg.cols, num_cores, 16u, core_c_start, core_c_len);

    uint32_t max_core_c = 0;
    for (uint32_t c = 0; c < num_cores; ++c) max_core_c = std::max(max_core_c, core_c_len[c]);
    if (max_core_c == 0) return 0;

    const uint32_t tn_max = std::min<uint32_t>(max_core_c, 128u);
    const uint32_t tm_max = std::min<uint32_t>(cfg.rows, 64u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Bf16));
    const uint32_t x_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t m_f32 = alloc(lmem_tensor_bytes(tm_max, 1, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_row_scale_mask_4core: LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t n_base = core_c_start[c];
        const uint32_t n_len = core_c_len[c];
        if (n_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t r0 = 0; r0 < cfg.rows; r0 += tm_max) {
            const uint32_t cr = std::min(tm_max, cfg.rows - r0);
            st.emit_dma_tensor(make_s2l_2d(cr, 1, 1, DmaFormat::Fp32,
                                           cfg.tag_mask,
                                           cfg.offset_mask + static_cast<uint64_t>(r0) * 4ULL,
                                           m_f32));
            for (uint32_t n_loc = 0; n_loc < n_len; n_loc += tn_max) {
                const uint32_t tn = std::min(tn_max, n_len - n_loc);
                const uint32_t n_abs = n_base + n_loc;
                const uint64_t elem_off = (static_cast<uint64_t>(r0) * cfg.cols + n_abs) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cr, tn, cfg.cols, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + elem_off, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cr, tn, x_f32, x_bf);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cr, tn, x_f32, x_f32, m_f32);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cr, tn, x_bf, x_f32);
                st.emit_dma_tensor(make_l2s_2d(cr, tn, cfg.cols, DmaFormat::Bf16,
                                               x_bf, cfg.tag_out, cfg.offset_out + elem_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_batched_transpose_2d_4core(MultiCoreCmdBuffer& cmd_buf,
                                         const BatchedTranspose2dBf16Config& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.batch == 0 || cfg.rows == 0 || cfg.cols == 0) {
        throw std::invalid_argument("BatchedTranspose2dBf16Config: invalid dimensions");
    }

    const uint32_t tr = std::min<uint32_t>(64u, cfg.rows);
    const uint32_t tc = std::min<uint32_t>(64u, cfg.cols);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t src_addr = alloc(lmem_tensor_bytes(tr, tc, TiuPrec::Bf16));
    const uint32_t dst_addr = alloc(lmem_tensor_bytes(tc, tr, TiuPrec::Bf16));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_batched_transpose_2d_4core: LMEM exceeds 256 KiB/lane");
    }

    uint32_t core_b_start[kCoreNum]{};
    uint32_t core_b_len[kCoreNum]{};
    split_range_across_cores(cfg.batch, num_cores, 1u, core_b_start, core_b_len);

    const uint64_t mat_bytes = static_cast<uint64_t>(cfg.rows) * cfg.cols * 2ULL;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t b0 = core_b_start[c];
        const uint32_t bl = core_b_len[c];
        if (bl == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t b = b0; b < b0 + bl; ++b) {
            const uint64_t b_off = static_cast<uint64_t>(b) * mat_bytes;
            for (uint32_t cl = 0; cl < cfg.cols; cl += tc) {
                const uint32_t cur_c = std::min(tc, cfg.cols - cl);
                for (uint32_t rl = 0; rl < cfg.rows; rl += tr) {
                    const uint32_t cur_r = std::min(tr, cfg.rows - rl);
                    const uint64_t in_off = cfg.offset_in + b_off +
                        (static_cast<uint64_t>(rl) * cfg.cols + cl) * 2ULL;
                    const uint64_t out_off = cfg.offset_out + b_off +
                        (static_cast<uint64_t>(cl) * cfg.rows + rl) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(cur_r, cur_c, cfg.cols, DmaFormat::Bf16,
                                                   cfg.tag_in, in_off, src_addr));
                    CwBcDesc ts;
                    ts.tsk_eu_typ = CwBcEuType::WcTs;
                    ts.opt_res0_prec = TiuPrec::Bf16;
                    ts.res0_n = 1;
                    ts.res0_c = static_cast<uint16_t>(cur_c);
                    ts.res0_h = 1;
                    ts.res0_w = static_cast<uint16_t>(cur_r);
                    ts.opd0_c = static_cast<uint16_t>(cur_r);
                    ts.opd0_w = static_cast<uint16_t>(cur_c);
                    ts.res0_addr = dst_addr;
                    ts.opd0_addr = src_addr;
                    st.emit_cw_bc(ts);
                    st.emit_dma_tensor(make_l2s_2d(cur_c, cur_r, cfg.rows, DmaFormat::Bf16,
                                                   dst_addr, cfg.tag_out, out_off));
                }
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_channel_affine_4core(MultiCoreCmdBuffer& cmd_buf, const ChannelAffineConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.N == 0 || (cfg.N % 16u) != 0) {
        throw std::invalid_argument("ChannelAffineConfig: M > 0 and N must be multiple of 16");
    }

    uint32_t core_n_start[kCoreNum]{};
    uint32_t core_n_len[kCoreNum]{};
    split_range_across_cores(cfg.N, num_cores, 16u, core_n_start, core_n_len);

    uint32_t max_n = 0;
    for (uint32_t c = 0; c < num_cores; ++c) max_n = std::max(max_n, core_n_len[c]);
    if (max_n == 0) return 0;

    const uint32_t tn_max = std::min<uint32_t>(max_n, 128u);
    const uint32_t tm_max = std::min<uint32_t>(cfg.M, 64u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Bf16));
    const uint32_t x_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t p0 = alloc(lmem_tensor_bytes(1, tn_max, TiuPrec::Fp32));
    const uint32_t s_bc = cfg.has_scale ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t b_bc = cfg.has_bias ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_channel_affine_4core: LMEM exceeds 256 KiB/lane");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t n_base = core_n_start[c];
        const uint32_t n_len = core_n_len[c];
        if (n_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t n_loc = 0; n_loc < n_len; n_loc += tn_max) {
            const uint32_t tn = std::min(tn_max, n_len - n_loc);
            const uint32_t n_abs = n_base + n_loc;
            if (cfg.has_scale) {
                st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.N, DmaFormat::Fp32,
                                               cfg.tag_params,
                                               cfg.offset_scale + static_cast<uint64_t>(n_abs) * 4ULL,
                                               p0));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, s_bc, p0);
            }
            if (cfg.has_bias) {
                st.emit_dma_tensor(make_s2l_2d(1, tn, cfg.N, DmaFormat::Fp32,
                                               cfg.tag_params,
                                               cfg.offset_bias + static_cast<uint64_t>(n_abs) * 4ULL,
                                               p0));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, b_bc, p0);
            }
            for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_max) {
                const uint32_t cm = std::min(tm_max, cfg.M - m0);
                const uint64_t elem_off = (static_cast<uint64_t>(m0) * cfg.N + n_abs) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cm, tn, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + elem_off, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cm, tn, x_f32, x_bf);
                if (cfg.has_scale) {
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, cm, tn, x_f32, x_f32, s_bc);
                }
                if (cfg.has_bias) {
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cm, tn, x_f32, x_f32, b_bc);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cm, tn, x_bf, x_f32);
                st.emit_dma_tensor(make_l2s_2d(cm, tn, cfg.N, DmaFormat::Bf16,
                                               x_bf, cfg.tag_out, cfg.offset_out + elem_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

uint32_t emit_wavenet_gated_act_4core(MultiCoreCmdBuffer& cmd_buf, const WaveNetGatedActConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.M == 0 || cfg.C == 0 || (cfg.C % 16u) != 0) {
        throw std::invalid_argument("WaveNetGatedActConfig: M > 0 and C must be multiple of 16");
    }

    uint32_t core_c_start[kCoreNum]{};
    uint32_t core_c_len[kCoreNum]{};
    split_range_across_cores(cfg.C, num_cores, 16u, core_c_start, core_c_len);

    uint32_t max_c = 0;
    for (uint32_t c = 0; c < num_cores; ++c) max_c = std::max(max_c, core_c_len[c]);
    if (max_c == 0) return 0;

    const uint32_t tn_max = std::min<uint32_t>(max_c, 64u);
    const uint32_t tm_max = std::min<uint32_t>(cfg.M, 64u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Bf16));
    const uint32_t a_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t b_f32 = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    uint32_t tmp[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 5; ++i) tmp[i] = alloc(lmem_tensor_bytes(tm_max, tn_max, TiuPrec::Fp32));
    const uint32_t p0 = cfg.has_cond_bias ? alloc(lmem_tensor_bytes(1, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t ga_bc = cfg.has_cond_bias ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t gb_bc = cfg.has_cond_bias ? alloc(lmem_tensor_bytes(kNpuNum, tn_max, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("emit_wavenet_gated_act_4core: LMEM exceeds 256 KiB/lane");
    }

    const uint32_t in_stride = 2u * cfg.C;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t c_base = core_c_start[c];
        const uint32_t c_len = core_c_len[c];
        if (c_len == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t n_loc = 0; n_loc < c_len; n_loc += tn_max) {
            const uint32_t tn = std::min(tn_max, c_len - n_loc);
            const uint32_t n_abs = c_base + n_loc;
            if (cfg.has_cond_bias) {
                st.emit_dma_tensor(make_s2l_2d(1, tn, in_stride, DmaFormat::Fp32,
                                               cfg.tag_cond,
                                               cfg.offset_cond + static_cast<uint64_t>(n_abs) * 4ULL,
                                               p0));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, ga_bc, p0);
                st.emit_dma_tensor(make_s2l_2d(1, tn, in_stride, DmaFormat::Fp32,
                                               cfg.tag_cond,
                                               cfg.offset_cond + static_cast<uint64_t>(cfg.C + n_abs) * 4ULL,
                                               p0));
                emit_lane_bcast(st, TiuPrec::Fp32, tn, gb_bc, p0);
            }
            for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_max) {
                const uint32_t cm = std::min(tm_max, cfg.M - m0);
                const uint64_t a_off = (static_cast<uint64_t>(m0) * in_stride + n_abs) * 2ULL;
                const uint64_t b_off = (static_cast<uint64_t>(m0) * in_stride + cfg.C + n_abs) * 2ULL;
                const uint64_t out_off = (static_cast<uint64_t>(m0) * cfg.C + n_abs) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(cm, tn, in_stride, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + a_off, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cm, tn, a_f32, x_bf);
                if (cfg.has_cond_bias) {
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cm, tn, a_f32, a_f32, ga_bc);
                }
                emit_lmem_fp32_tanh(st, cm, tn, a_f32, a_f32, tmp[0], tmp[1], tmp[2], tmp[3]);

                st.emit_dma_tensor(make_s2l_2d(cm, tn, in_stride, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + b_off, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cm, tn, b_f32, x_bf);
                if (cfg.has_cond_bias) {
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cm, tn, b_f32, b_f32, gb_bc);
                }
                emit_lmem_fp32_sigmoid(st, cm, tn, b_f32, b_f32, tmp[0], tmp[1], tmp[2], tmp[3]);

                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, cm, tn, a_f32, a_f32, b_f32);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cm, tn, x_bf, a_f32);
                st.emit_dma_tensor(make_l2s_2d(cm, tn, cfg.C, DmaFormat::Bf16,
                                               x_bf, cfg.tag_out, cfg.offset_out + out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

RelPosSelfAttnScratchPlan plan_relpos_self_attn_scratch(uint32_t S, uint32_t n_heads, uint32_t head_dim,
                                                        uint32_t S_kv) {
    const uint32_t skv = S_kv ? S_kv : S;
    if (S == 0 || skv < S || n_heads == 0 || head_dim == 0 || (head_dim % 8u) != 0) {
        throw std::invalid_argument("RelPosSelfAttnConfig: invalid dimensions");
    }
    RelPosSelfAttnScratchPlan sp;
    sp.b_q = std::min<uint32_t>(S, 64u);
    sp.b_kv = (skv <= 256u) ? 64u : 128u;
    sp.s_pad = align_up(skv, sp.b_kv);
    const uint32_t p_len = 2u * skv - 1u;
    sp.p_pad = std::max<uint32_t>(p_len, S + sp.s_pad - 1u);
    sp.kv_bytes = align_up(static_cast<uint64_t>(n_heads) * sp.s_pad * head_dim * sizeof(uint16_t), 4096ULL);
    sp.p_bytes = align_up(static_cast<uint64_t>(n_heads) * sp.p_pad * head_dim * sizeof(uint16_t), 4096ULL);
    return sp;
}

uint32_t emit_relpos_self_attn_4core(MultiCoreCmdBuffer& cmd_buf, const RelPosSelfAttnConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t S_q = cfg.S;
    const uint32_t S_kv = cfg.S_kv ? cfg.S_kv : cfg.S;
    const auto sp = plan_relpos_self_attn_scratch(S_q, cfg.n_heads, cfg.head_dim, S_kv);
    const uint32_t S_prefix = S_kv - S_q;
    if (S_prefix > 0 && !cfg.has_kv_prefix) {
        throw std::invalid_argument("RelPosSelfAttnConfig: S_kv > S requires has_kv_prefix=true");
    }

    const uint32_t D = cfg.head_dim;
    const uint32_t H = cfg.n_heads * D;
    const uint32_t q_stride = cfg.q_row_stride ? cfg.q_row_stride : H;
    const uint32_t k_stride = cfg.k_row_stride ? cfg.k_row_stride : H;
    const uint32_t v_stride = cfg.v_row_stride ? cfg.v_row_stride : H;
    const float attn_scale = (cfg.attn_scale > 0.0f)
                                 ? cfg.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(D)));

    const uint32_t B_q = sp.b_q;
    const uint32_t B_kv = sp.b_kv;
    const uint32_t S_pad = sp.s_pad;
    const uint32_t P_len = 2u * S_kv - 1u;
    const uint32_t P_pad = sp.p_pad;
    const uint32_t W_p_max = B_q + B_kv - 1u;
    const uint32_t num_kv_blocks = S_pad / B_kv;
    const bool has_tail_pad = (!cfg.has_key_mask && !cfg.has_attn_mask_2d && S_pad > S_kv);
    const uint32_t prep_tile = 64u;
    const uint32_t prep_f32_tile = 32u;

    const uint32_t s_c_str = align_up(B_kv, kEuBytes / 4u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t q_bf_addr = alloc(lmem_tensor_bytes(std::max(B_q, prep_tile), D, TiuPrec::Bf16));
    const uint32_t prefix_f32_addr =
        (cfg.has_kv_prefix && cfg.kv_prefix_is_f32)
            ? alloc(lmem_tensor_bytes(prep_f32_tile, D, TiuPrec::Fp32))
            : 0u;
    const uint32_t q_u_bf_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : q_bf_addr;
    const uint32_t q_v_bf_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Bf16)) : q_bf_addr;
    const uint32_t q_f32_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32)) : 0u;
    const uint32_t q_tmp_f32_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(B_q, D, TiuPrec::Fp32)) : 0u;
    const uint32_t bu0_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t bu_bc_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;
    const uint32_t bv0_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(1, D, TiuPrec::Fp32)) : 0u;
    const uint32_t bv_bc_addr = cfg.has_pos_bias ? alloc(lmem_tensor_bytes(kNpuNum, D, TiuPrec::Fp32)) : 0u;

    const uint32_t k_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t v_blk_bf[2] = {
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(B_kv, D, TiuPrec::Bf16)),
    };
    const uint32_t p_win_bf[2] = {
        alloc(lmem_tensor_bytes(W_p_max, D, TiuPrec::Bf16)),
        alloc(lmem_tensor_bytes(W_p_max, D, TiuPrec::Bf16)),
    };

    const uint32_t s_bf_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Bf16));
    const uint32_t s_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t bd_f32_addr = alloc(lmem_tensor_bytes(B_q, W_p_max, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t0_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t1_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));
    const uint32_t exp_t2_addr = alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32));

    const uint32_t kmask0_addr[2] = {
        (cfg.has_key_mask || has_tail_pad) ? alloc(lmem_tensor_bytes(1, B_kv, TiuPrec::Fp32)) : 0u,
        cfg.has_key_mask ? alloc(lmem_tensor_bytes(1, B_kv, TiuPrec::Fp32)) : 0u,
    };
    const uint32_t kmask_bc_addr = (cfg.has_key_mask || has_tail_pad)
                                       ? alloc(lmem_tensor_bytes(kNpuNum, B_kv, TiuPrec::Fp32))
                                       : 0u;
    const uint32_t mask2d_addr[2] = {
        cfg.has_attn_mask_2d ? alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32)) : 0u,
        cfg.has_attn_mask_2d ? alloc(lmem_tensor_bytes(B_q, B_kv, TiuPrec::Fp32)) : 0u,
    };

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
        throw std::runtime_error("emit_relpos_self_attn_4core: LMEM exceeds 256 KiB/lane");
    }

    uint32_t core_h_start[kCoreNum]{};
    uint32_t core_h_len[kCoreNum]{};
    split_range_across_cores(cfg.n_heads, num_cores, 1u, core_h_start, core_h_len);

    const uint64_t kv_head_stride_bytes = static_cast<uint64_t>(S_pad) * D * 2ULL;
    const uint64_t p_head_stride_bytes = static_cast<uint64_t>(P_pad) * D * 2ULL;
    const uint64_t prefix_elem_bytes = cfg.kv_prefix_is_f32 ? 4ULL : 2ULL;
    const uint64_t prefix_head_stride_bytes = static_cast<uint64_t>(S_prefix) * D * prefix_elem_bytes;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t h0 = core_h_start[c];
        const uint32_t h_cnt = core_h_len[c];
        if (h_cnt == 0) continue;
        auto& st = cmd_buf.core(c);

        if (has_tail_pad) {
            st.emit_dma_tensor(make_s2l_2d(1, B_kv, B_kv, DmaFormat::Fp32,
                                           cfg.tag_dynamic, cfg.offset_key_mask, kmask0_addr[0]));
            emit_lane_bcast(st, TiuPrec::Fp32, B_kv, kmask_bc_addr, kmask0_addr[0]);
        }

        for (uint32_t lh = 0; lh < h_cnt; ++lh) {
            const uint32_t h = h0 + lh;
            const uint64_t h_kv_base = static_cast<uint64_t>(h) * kv_head_stride_bytes;
            const uint64_t h_p_base = static_cast<uint64_t>(h) * p_head_stride_bytes;

            // Step A0: Optional streaming KV prefix load into head-major [0 .. S_prefix)
            if (cfg.has_kv_prefix && S_prefix > 0) {
                const uint64_t h_pref_base = static_cast<uint64_t>(h) * prefix_head_stride_bytes;
                const uint32_t ptile = cfg.kv_prefix_is_f32 ? prep_f32_tile : prep_tile;
                for (uint32_t r = 0; r < S_prefix; r += ptile) {
                    const uint32_t cr = std::min(ptile, S_prefix - r);
                    const uint64_t src_off = h_pref_base + static_cast<uint64_t>(r) * D * prefix_elem_bytes;
                    const uint64_t dst_off = h_kv_base + static_cast<uint64_t>(r) * D * 2ULL;
                    if (cfg.kv_prefix_is_f32) {
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Fp32,
                                                       cfg.tag_kv_prefix_in,
                                                       cfg.offset_kv_k_prefix_in + src_off, prefix_f32_addr));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cr, D, q_bf_addr, prefix_f32_addr);
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                       q_bf_addr, cfg.tag_act, cfg.offset_k_hm + dst_off));
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Fp32,
                                                       cfg.tag_kv_prefix_in,
                                                       cfg.offset_kv_v_prefix_in + src_off, prefix_f32_addr));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cr, D, q_bf_addr, prefix_f32_addr);
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                       q_bf_addr, cfg.tag_act, cfg.offset_v_hm + dst_off));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                       cfg.tag_kv_prefix_in,
                                                       cfg.offset_kv_k_prefix_in + src_off, q_bf_addr));
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                       q_bf_addr, cfg.tag_act, cfg.offset_k_hm + dst_off));
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                       cfg.tag_kv_prefix_in,
                                                       cfg.offset_kv_v_prefix_in + src_off, q_bf_addr));
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                       q_bf_addr, cfg.tag_act, cfg.offset_v_hm + dst_off));
                    }
                }
            }

            // Step A: Pack current K, V into head-major [S_prefix .. S_kv) and P_rel into head-major [P_pad, D]
            for (uint32_t r = 0; r < S_q; r += prep_tile) {
                const uint32_t cr = std::min(prep_tile, S_q - r);
                const uint64_t dst_off = h_kv_base + static_cast<uint64_t>(S_prefix + r) * D * 2ULL;
                const uint64_t k_src = (static_cast<uint64_t>(r) * k_stride + h * D) * 2ULL;
                const uint64_t v_src = (static_cast<uint64_t>(r) * v_stride + h * D) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cr, D, k_stride, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_k + k_src, q_bf_addr));
                st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                               q_bf_addr, cfg.tag_act, cfg.offset_k_hm + dst_off));
                st.emit_dma_tensor(make_s2l_2d(cr, D, v_stride, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_v + v_src, q_bf_addr));
                st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                               q_bf_addr, cfg.tag_act, cfg.offset_v_hm + dst_off));
            }
            if (cfg.has_kv_prefix && cfg.write_kv_prefix && S_prefix > 0) {
                // Write last S_prefix rows of [prefix | curr], i.e. rows [S_q .. S_kv), to next prefix out
                const uint64_t h_pref_base = static_cast<uint64_t>(h) * prefix_head_stride_bytes;
                const uint32_t ptile = cfg.kv_prefix_is_f32 ? prep_f32_tile : prep_tile;
                for (uint32_t r = 0; r < S_prefix; r += ptile) {
                    const uint32_t cr = std::min(ptile, S_prefix - r);
                    const uint64_t src_off = h_kv_base + static_cast<uint64_t>(S_q + r) * D * 2ULL;
                    const uint64_t dst_off = h_pref_base + static_cast<uint64_t>(r) * D * prefix_elem_bytes;
                    if (cfg.kv_prefix_is_f32) {
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_k_hm + src_off, q_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cr, D, prefix_f32_addr, q_bf_addr);
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Fp32,
                                                       prefix_f32_addr, cfg.tag_kv_prefix_out,
                                                       cfg.offset_kv_k_prefix_out + dst_off));
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_v_hm + src_off, q_bf_addr));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cr, D, prefix_f32_addr, q_bf_addr);
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Fp32,
                                                       prefix_f32_addr, cfg.tag_kv_prefix_out,
                                                       cfg.offset_kv_v_prefix_out + dst_off));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_k_hm + src_off, q_bf_addr));
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                       q_bf_addr, cfg.tag_kv_prefix_out,
                                                       cfg.offset_kv_k_prefix_out + dst_off));
                        st.emit_dma_tensor(make_s2l_2d(cr, D, D, DmaFormat::Bf16,
                                                       cfg.tag_act, cfg.offset_v_hm + src_off, q_bf_addr));
                        st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                       q_bf_addr, cfg.tag_kv_prefix_out,
                                                       cfg.offset_kv_v_prefix_out + dst_off));
                    }
                }
            }
            if (S_pad > S_kv) {
                const uint32_t tail = S_pad - S_kv;
                for (uint32_t r = 0; r < tail; r += prep_tile) {
                    const uint32_t cr = std::min(prep_tile, tail - r);
                    const uint64_t dst_off = h_kv_base + static_cast<uint64_t>(S_kv + r) * D * 2ULL;
                    emit_ar_zero_f32(st, cr, D / 2u, q_bf_addr);
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   q_bf_addr, cfg.tag_act, cfg.offset_k_hm + dst_off));
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   q_bf_addr, cfg.tag_act, cfg.offset_v_hm + dst_off));
                }
            }
            for (uint32_t r = 0; r < P_len; r += prep_tile) {
                const uint32_t cr = std::min(prep_tile, P_len - r);
                const uint64_t p_src = (static_cast<uint64_t>(r) * H + h * D) * 2ULL;
                const uint64_t dst_off = h_p_base + static_cast<uint64_t>(r) * D * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(cr, D, H, DmaFormat::Bf16,
                                               cfg.tag_p_rel, cfg.offset_p_rel + p_src, q_bf_addr));
                st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                               q_bf_addr, cfg.tag_act, cfg.offset_p_hm + dst_off));
            }
            if (P_pad > P_len) {
                const uint32_t tail = P_pad - P_len;
                for (uint32_t r = 0; r < tail; r += prep_tile) {
                    const uint32_t cr = std::min(prep_tile, tail - r);
                    const uint64_t dst_off = h_p_base + static_cast<uint64_t>(P_len + r) * D * 2ULL;
                    emit_ar_zero_f32(st, cr, D / 2u, q_bf_addr);
                    st.emit_dma_tensor(make_l2s_2d(cr, D, D, DmaFormat::Bf16,
                                                   q_bf_addr, cfg.tag_act, cfg.offset_p_hm + dst_off));
                }
            }

            if (cfg.has_pos_bias) {
                st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32,
                                               cfg.tag_weights,
                                               cfg.offset_pos_bias_u + static_cast<uint64_t>(h) * D * 4ULL,
                                               bu0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, D, bu_bc_addr, bu0_addr);
                st.emit_dma_tensor(make_s2l_2d(1, D, D, DmaFormat::Fp32,
                                               cfg.tag_weights,
                                               cfg.offset_pos_bias_v + static_cast<uint64_t>(h) * D * 4ULL,
                                               bv0_addr));
                emit_lane_bcast(st, TiuPrec::Fp32, D, bv_bc_addr, bv0_addr);
            }

            // Step B: Double-Buffered Online RelPos FlashAttention
            for (uint32_t q_off = 0; q_off < S_q; q_off += B_q) {
                const uint32_t cur_bq = std::min(B_q, S_q - q_off);
                const uint32_t W_p = cur_bq + B_kv - 1u;
                const uint32_t bd_c_str = align_up(W_p, kEuBytes / 4u);
                const uint64_t q_in_off = (static_cast<uint64_t>(q_off) * q_stride + h * D) * 2ULL;
                const uint64_t out_off = (static_cast<uint64_t>(q_off) * H + h * D) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(cur_bq, D, q_stride, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_q + q_in_off, q_bf_addr));
                if (cfg.has_pos_bias) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, cur_bq, D, q_f32_addr, q_bf_addr);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D,
                                    q_tmp_f32_addr, q_f32_addr, bu_bc_addr);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, q_u_bf_addr, q_tmp_f32_addr);
                    emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, D,
                                    q_tmp_f32_addr, q_f32_addr, bv_bc_addr);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, q_v_bf_addr, q_tmp_f32_addr);
                }

                auto load_kv_p_blk = [&](uint32_t blk) {
                    const uint32_t slot = blk & 1u;
                    const uint32_t kv_off = blk * B_kv;
                    const uint64_t kv_blk_off = h_kv_base + static_cast<uint64_t>(kv_off) * D * 2ULL;
                    const uint32_t p_base = ((S_q - 1u) - (q_off + cur_bq - 1u)) + kv_off;
                    const uint64_t p_blk_off = h_p_base + static_cast<uint64_t>(p_base) * D * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_k_hm + kv_blk_off, k_blk_bf[slot]));
                    st.emit_dma_tensor(make_s2l_2d(B_kv, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_v_hm + kv_blk_off, v_blk_bf[slot]));
                    st.emit_dma_tensor(make_s2l_2d(W_p, D, D, DmaFormat::Bf16,
                                                   cfg.tag_act, cfg.offset_p_hm + p_blk_off, p_win_bf[slot]));
                    if (cfg.has_attn_mask_2d) {
                        const uint64_t m_off = cfg.offset_key_mask +
                            (static_cast<uint64_t>(q_off) * S_pad + kv_off) * 4ULL;
                        st.emit_dma_tensor(make_s2l_2d(cur_bq, B_kv, S_pad, DmaFormat::Fp32,
                                                       cfg.tag_dynamic, m_off, mask2d_addr[slot]));
                    } else if (cfg.has_key_mask) {
                        st.emit_dma_tensor(make_s2l_2d(1, B_kv, B_kv, DmaFormat::Fp32,
                                                       cfg.tag_dynamic,
                                                       cfg.offset_key_mask + static_cast<uint64_t>(kv_off) * 4ULL,
                                                       kmask0_addr[slot]));
                    }
                };

                load_kv_p_blk(0);

                for (uint32_t blk = 0; blk < num_kv_blocks; ++blk) {
                    const uint32_t slot = blk & 1u;

                    st.parallel_begin();
                    if (blk + 1u < num_kv_blocks) {
                        load_kv_p_blk(blk + 1u);
                    }

                    // Content scores AC: Q_u [cur_bq, D] @ K [B_kv, D]^T -> [cur_bq, B_kv] Fp32
                    st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, B_kv, B_kv, D,
                                         q_u_bf_addr, k_blk_bf[slot], s_f32_addr, TiuPrec::Fp32));
                    // RelPos scores BD: Q_v [cur_bq, D] @ P_win [W_p, D]^T -> [cur_bq, W_p] Fp32
                    st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bq, W_p, W_p, D,
                                         q_v_bf_addr, p_win_bf[slot], bd_f32_addr, TiuPrec::Fp32));

                    // Exact Transformer-XL relative shift in LMEM:
                    //   s[row, 0..B_kv-1] += bd[row, (cur_bq - 1 - row) .. (cur_bq - 1 - row) + B_kv - 1]
                    for (uint32_t row = 0; row < cur_bq; ++row) {
                        const uint32_t lane = row % kNpuNum;
                        const uint32_t c_blk = row / kNpuNum;
                        const uint32_t col_start = (cur_bq - 1u) - row;
                        const uint32_t sc_addr = s_f32_addr + lane * kLaneSize +
                                                 (c_blk * s_c_str) * 4u;
                        const uint32_t bd_addr = bd_f32_addr + lane * kLaneSize +
                                                 (c_blk * bd_c_str + col_start) * 4u;
                        ArDesc add;
                        add.tsk_eu_typ = ArEuType::Add;
                        add.tsk_opd_num = 2;
                        add.opt_res0_prec = TiuPrec::Fp32;
                        add.opt_opd0_prec = TiuPrec::Fp32;
                        add.opt_opd1_prec = TiuPrec::Fp32;
                        add.short_res0_str = ShortStride::UserStride;
                        add.short_opd0_str = ShortStride::UserStride;
                        add.short_opd1_str = ShortStride::UserStride;
                        add.res0_n = 1;
                        add.res0_c = 1;
                        add.res0_h = 1;
                        add.res0_w = static_cast<uint16_t>(B_kv);
                        add.res0_w_str = 1;
                        add.opd0_w_str = 1;
                        add.opd1_w_str = 1;
                        add.res0_addr = sc_addr;
                        add.opd0_addr = sc_addr;
                        add.opd1_addr = bd_addr;
                        st.emit_ar(add);
                    }

                    if (attn_scale != 1.0f) {
                        emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bq, B_kv,
                                      s_f32_addr, s_f32_addr, f32_bits(attn_scale));
                    }
                    if (cfg.has_attn_mask_2d) {
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                    s_f32_addr, s_f32_addr, mask2d_addr[slot]);
                    } else if (cfg.has_key_mask) {
                        emit_lane_bcast(st, TiuPrec::Fp32, B_kv, kmask_bc_addr, kmask0_addr[slot]);
                        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                        s_f32_addr, s_f32_addr, kmask_bc_addr);
                    } else if (has_tail_pad && blk + 1u == num_kv_blocks) {
                        emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, cur_bq, B_kv,
                                        s_f32_addr, s_f32_addr, kmask_bc_addr);
                    }

                    const uint32_t prev_max = (blk & 1u) ? m_new_addr : m_prev_addr;
                    const uint32_t next_max = (blk & 1u) ? m_prev_addr : m_new_addr;
                    const uint32_t block_max = blk ? m_blk_addr : next_max;
                    emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bq, B_kv, block_max, s_f32_addr);

                    if (blk == 0) {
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
                        emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, cur_bq, 1,
                                    next_max, prev_max, m_blk_addr);
                        emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, cur_bq, 1,
                                    alpha_addr, prev_max, next_max);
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
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bq, D, pv_bf_addr, o_acc_addr);
                st.emit_dma_tensor(make_l2s_2d(cur_bq, D, H, DmaFormat::Bf16,
                                               pv_bf_addr, cfg.tag_act, cfg.offset_out + out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

std::vector<float> pack_conv2d_dw_weight_to_f32(const float* src_kwkhc,
                                                uint32_t KW, uint32_t KH, uint32_t C) {
    std::vector<float> out(static_cast<size_t>(KH) * KW * C, 0.0f);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t ky = 0; ky < KH; ++ky) {
            for (uint32_t kx = 0; kx < KW; ++kx) {
                out[(static_cast<size_t>(ky) * KW + kx) * C + c] =
                    src_kwkhc[(static_cast<size_t>(c) * KH + ky) * KW + kx];
            }
        }
    }
    return out;
}

std::vector<float> pack_dw_conv1d_weight_kc_to_time_major(const float* src_ck,
                                                          uint32_t K, uint32_t C) {
    std::vector<float> out(static_cast<size_t>(K) * C, 0.0f);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t k = 0; k < K; ++k) {
            out[static_cast<size_t>(k) * C + c] = src_ck[static_cast<size_t>(c) * K + k];
        }
    }
    return out;
}

// ============================================================================
// 5. Pure FP32 CPU Reference Helpers
// ============================================================================

std::vector<float> cpu_ref_conv1d(const float* x_lc, uint32_t L_in, uint32_t C_in,
                                  const float* w_kocic, uint32_t C_out,
                                  uint32_t K_w, uint32_t stride, uint32_t padding, uint32_t dilation,
                                  const float* bias, MatMulPostAct post_act) {
    const uint32_t L_out = conv1d_output_length(L_in, K_w, stride, padding, dilation);
    std::vector<float> out(static_cast<size_t>(L_out) * C_out, 0.0f);
    for (uint32_t t = 0; t < L_out; ++t) {
        for (uint32_t oc = 0; oc < C_out; ++oc) {
            double acc = bias ? static_cast<double>(bias[oc]) : 0.0;
            for (uint32_t k = 0; k < K_w; ++k) {
                const int64_t ti = static_cast<int64_t>(t) * stride +
                                   static_cast<int64_t>(k) * dilation -
                                   static_cast<int64_t>(padding);
                if (ti < 0 || ti >= static_cast<int64_t>(L_in)) continue;
                const float* xr = x_lc + static_cast<size_t>(ti) * C_in;
                const float* wr = w_kocic + (static_cast<size_t>(k) * C_out + oc) * C_in;
                for (uint32_t ic = 0; ic < C_in; ++ic) {
                    acc += static_cast<double>(xr[ic]) * static_cast<double>(wr[ic]);
                }
            }
            float y = static_cast<float>(acc);
            if (post_act == MatMulPostAct::GeluTanh) {
                constexpr float kSqrt2OverPi = 0.7978845608028654f;
                y = 0.5f * y * (1.0f + std::tanh(kSqrt2OverPi * (y + 0.044715f * y * y * y)));
            } else if (post_act == MatMulPostAct::GeluErf) {
                constexpr float kInvSqrt2 = 0.7071067811865475f;
                y = 0.5f * y * (1.0f + std::erff(y * kInvSqrt2));
            } else if (post_act == MatMulPostAct::Relu) {
                y = std::max(0.0f, y);
            } else if (post_act == MatMulPostAct::Sigmoid) {
                y = 1.0f / (1.0f + std::exp(-y));
            }
            out[static_cast<size_t>(t) * C_out + oc] = y;
        }
    }
    return out;
}

std::vector<float> cpu_ref_audio_attn(const float* q, const float* k, const float* v,
                                      uint32_t S_q, uint32_t S_kv, uint32_t n_heads, uint32_t head_dim,
                                      float attn_scale, const float* attn_mask,
                                      float q_scale, float k_scale) {
    const uint32_t H = n_heads * head_dim;
    const float sc = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    std::vector<float> out(static_cast<size_t>(S_q) * H, 0.0f);
    std::vector<float> scores(S_kv, 0.0f);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t i = 0; i < S_q; ++i) {
            const float* qi = q + static_cast<size_t>(i) * H + h * head_dim;
            float max_s = -std::numeric_limits<float>::infinity();
            for (uint32_t j = 0; j < S_kv; ++j) {
                const float* kj = k + static_cast<size_t>(j) * H + h * head_dim;
                double dot = 0.0;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(qi[d] * q_scale) * static_cast<double>(kj[d] * k_scale);
                }
                float s = static_cast<float>(dot) * sc;
                if (attn_mask) {
                    s += attn_mask[static_cast<size_t>(i) * S_kv + j];
                }
                scores[j] = s;
                if (s > max_s) max_s = s;
            }
            double sum_e = 0.0;
            for (uint32_t j = 0; j < S_kv; ++j) {
                scores[j] = std::exp(scores[j] - max_s);
                sum_e += scores[j];
            }
            const float inv = (sum_e > 0.0) ? static_cast<float>(1.0 / sum_e) : 0.0f;
            float* oi = out.data() + static_cast<size_t>(i) * H + h * head_dim;
            for (uint32_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (uint32_t j = 0; j < S_kv; ++j) {
                    acc += static_cast<double>(scores[j] * inv) *
                           static_cast<double>(v[static_cast<size_t>(j) * H + h * head_dim + d]);
                }
                oi[d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_conv2d_dw(const float* x_nhwc, uint32_t IH, uint32_t IW, uint32_t C,
                                     const float* w_khkwc, uint32_t KH, uint32_t KW,
                                     uint32_t stride_h, uint32_t stride_w,
                                     uint32_t pad_h, uint32_t pad_w,
                                     uint32_t dil_h, uint32_t dil_w,
                                     const float* bias, AudioConvAct post_act) {
    const uint32_t OH = conv1d_output_length(IH, KH, stride_h, pad_h, dil_h);
    const uint32_t OW = conv1d_output_length(IW, KW, stride_w, pad_w, dil_w);
    std::vector<float> out(static_cast<size_t>(OH) * OW * C, 0.0f);
    for (uint32_t oh = 0; oh < OH; ++oh) {
        for (uint32_t ow = 0; ow < OW; ++ow) {
            for (uint32_t c = 0; c < C; ++c) {
                double acc = bias ? static_cast<double>(bias[c]) : 0.0;
                for (uint32_t ky = 0; ky < KH; ++ky) {
                    const int64_t ih = static_cast<int64_t>(oh) * stride_h +
                                       static_cast<int64_t>(ky) * dil_h -
                                       static_cast<int64_t>(pad_h);
                    if (ih < 0 || ih >= static_cast<int64_t>(IH)) continue;
                    for (uint32_t kx = 0; kx < KW; ++kx) {
                        const int64_t iw = static_cast<int64_t>(ow) * stride_w +
                                           static_cast<int64_t>(kx) * dil_w -
                                           static_cast<int64_t>(pad_w);
                        if (iw < 0 || iw >= static_cast<int64_t>(IW)) continue;
                        const float xv = x_nhwc[(static_cast<size_t>(ih) * IW + static_cast<size_t>(iw)) * C + c];
                        const float wv = w_khkwc[(static_cast<size_t>(ky) * KW + kx) * C + c];
                        acc += static_cast<double>(xv) * static_cast<double>(wv);
                    }
                }
                out[(static_cast<size_t>(oh) * OW + ow) * C + c] =
                    apply_audio_conv_act_scalar(static_cast<float>(acc), post_act);
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_conformer_dw_conv(const float* x_in, uint32_t S, uint32_t C,
                                             const float* dw_w_kc, uint32_t K,
                                             uint32_t pad_left, uint32_t pad_right,
                                             bool fused_glu_sigmoid,
                                             const float* dw_b,
                                             const float* norm_w, const float* norm_b,
                                             AudioConvAct post_act) {
    const uint32_t S_pad = pad_left + S + pad_right;
    std::vector<float> gated(static_cast<size_t>(S_pad) * C, 0.0f);
    for (uint32_t t = 0; t < S; ++t) {
        float* dst = gated.data() + static_cast<size_t>(pad_left + t) * C;
        if (fused_glu_sigmoid) {
            const float* src_v = x_in + static_cast<size_t>(t) * 2u * C;
            const float* src_g = src_v + C;
            for (uint32_t c = 0; c < C; ++c) {
                dst[c] = src_v[c] / (1.0f + std::exp(-src_g[c]));
            }
        } else {
            std::memcpy(dst, x_in + static_cast<size_t>(t) * C, static_cast<size_t>(C) * sizeof(float));
        }
    }
    std::vector<float> out(static_cast<size_t>(S) * C, 0.0f);
    for (uint32_t t = 0; t < S; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            double acc = dw_b ? static_cast<double>(dw_b[c]) : 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                acc += static_cast<double>(gated[static_cast<size_t>(t + k) * C + c]) *
                       static_cast<double>(dw_w_kc[static_cast<size_t>(k) * C + c]);
            }
            float y = static_cast<float>(acc);
            if (norm_w && norm_b) {
                y = y * norm_w[c] + norm_b[c];
            }
            out[static_cast<size_t>(t) * C + c] = apply_audio_conv_act_scalar(y, post_act);
        }
    }
    return out;
}

void emit_stft_mel_f32_4core(MultiCoreCmdBuffer& cmd, const StftMelF32Config& cfg) {
    if (cfg.n_frames == 0 || cfg.frame_size_pad == 0 || (cfg.frame_size_pad % 16u) != 0 ||
        cfg.n_fft_pad == 0 || (cfg.n_fft_pad % 32u) != 0 ||
        cfg.n_mel_pad == 0 || (cfg.n_mel_pad % 32u) != 0) {
        throw std::invalid_argument("emit_stft_mel_f32_4core: invalid dimensions");
    }

    const uint32_t nc = cmd.num_cores();
    const uint32_t f_pad = cfg.frame_size_pad;
    const uint32_t n_fft = cfg.n_fft_pad;
    const uint32_t n_mel = cfg.n_mel_pad;
    const uint32_t n_mel_blks = n_mel / 32u;
    const uint32_t n_fft_blks = n_fft / 32u;

    // Use exact per-lane tensor footprint (div_up(32, kNpuNum) = 2 rows/lane on 16-lane CV84X6).
    const uint32_t sz_x = lmem_tensor_bytes(32u, f_pad, TiuPrec::Fp32);
    const uint32_t sz_wdft = lmem_tensor_bytes(32u, f_pad, TiuPrec::Fp32);
    const uint32_t sz_32 = lmem_tensor_bytes(32u, 32u, TiuPrec::Fp32);

    const uint32_t addr_x = 0u;
    const uint32_t addr_wdft = addr_x + sz_x;
    const uint32_t addr_re = addr_wdft + sz_wdft;
    const uint32_t addr_im = addr_re + sz_32;
    const uint32_t addr_wmel = addr_im + sz_32;
    const uint32_t addr_mel_base = addr_wmel + sz_32;

    if (addr_mel_base + n_mel_blks * sz_32 > kLaneSize) {
        throw std::invalid_argument("emit_stft_mel_f32_4core: LMEM overflow");
    }

    for (uint32_t core = 0; core < nc; ++core) {
        auto& st = cmd.core(core);
        const uint32_t m_start = (cfg.n_frames * core) / nc;
        const uint32_t m_end = (cfg.n_frames * (core + 1u)) / nc;
        if (m_start >= m_end) continue;

        for (uint32_t m0 = m_start; m0 < m_end; m0 += 32u) {
            const uint32_t mt = std::min<uint32_t>(32u, m_end - m0);
            const uint64_t x_off = cfg.offset_in + static_cast<uint64_t>(m0) * f_pad * 4ULL;
            st.emit_dma_tensor(make_s2l_2d(mt, f_pad, f_pad, DmaFormat::Fp32, cfg.tag_in, x_off, addr_x));

            for (uint32_t kb = 0; kb < n_fft_blks; ++kb) {
                const uint32_t k0 = kb * 32u;
                // Re = X[mt, f_pad] @ W_re[32, f_pad]^T -> addr_re [mt, 32] F32
                const uint64_t wre_off = cfg.offset_w_re + static_cast<uint64_t>(k0) * f_pad * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(32u, f_pad, f_pad, DmaFormat::Fp32, cfg.tag_w, wre_off, addr_wdft));
                {
                    Mm2Desc mm;
                    mm.tsk_eu_typ = Mm2EuType::NT;
                    mm.opt_opd0_prec = TiuPrec::Fp32;
                    mm.opt_opd1_prec = TiuPrec::Fp32;
                    mm.opt_opd2_prec = TiuPrec::Fp32;
                    mm.opt_res0_prec = TiuPrec::Fp32;
                    mm.opt_opd2_const = 1;
                    mm.opt_res_add = 0;
                    mm.res0_c = static_cast<uint16_t>(mt);
                    mm.res0_w = 32u;
                    mm.opd1_c = 32u;
                    mm.opd1_w = static_cast<uint16_t>(f_pad);
                    mm.opd0_addr = addr_x;
                    mm.opd1_addr = addr_wdft;
                    mm.res0_addr = addr_re;
                    st.emit_mm2(mm);
                }
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, mt, 32u, addr_re, addr_re, addr_re);

                // Im = X[mt, f_pad] @ W_im[32, f_pad]^T -> addr_im [mt, 32] F32
                const uint64_t wim_off = cfg.offset_w_im + static_cast<uint64_t>(k0) * f_pad * 4ULL;
                st.emit_dma_tensor(make_s2l_2d(32u, f_pad, f_pad, DmaFormat::Fp32, cfg.tag_w, wim_off, addr_wdft));
                {
                    Mm2Desc mm;
                    mm.tsk_eu_typ = Mm2EuType::NT;
                    mm.opt_opd0_prec = TiuPrec::Fp32;
                    mm.opt_opd1_prec = TiuPrec::Fp32;
                    mm.opt_opd2_prec = TiuPrec::Fp32;
                    mm.opt_res0_prec = TiuPrec::Fp32;
                    mm.opt_opd2_const = 1;
                    mm.opt_res_add = 0;
                    mm.res0_c = static_cast<uint16_t>(mt);
                    mm.res0_w = 32u;
                    mm.opd1_c = 32u;
                    mm.opd1_w = static_cast<uint16_t>(f_pad);
                    mm.opd0_addr = addr_x;
                    mm.opd1_addr = addr_wdft;
                    mm.res0_addr = addr_im;
                    st.emit_mm2(mm);
                }
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, mt, 32u, addr_im, addr_im, addr_im);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, mt, 32u, addr_re, addr_re, addr_im);
                if (cfg.use_magnitude) {
                    // NaN-free FP32 sqrt(p) = p * rsqrt(max(p, 1e-30f)): exact 0.0f on silence frames
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, mt, 32u, addr_im, addr_re, f32_bits(1e-30f));
                    SfuDesc s;
                    s.tsk_eu_typ = SfuEuType::Rsqrt;
                    s.opt_res0_prec = TiuPrec::Fp32;
                    s.opt_opd0_prec = TiuPrec::Fp32;
                    s.opd2_n_str = 2; // 3 NR iterations -> full FP32 accuracy
                    s.res0_n = 1;
                    s.res0_c = static_cast<uint16_t>(mt);
                    s.res0_h = 1;
                    s.res0_w = 32u;
                    s.res0_addr = addr_im;
                    s.opd0_addr = addr_im;
                    st.emit_sfu(s);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, mt, 32u, addr_re, addr_re, addr_im);
                }

                // Accumulate Mel_blk += Power[mt, 32] @ W_mel[32, 32]^T
                for (uint32_t mb = 0; mb < n_mel_blks; ++mb) {
                    const uint32_t mel0 = mb * 32u;
                    const uint64_t wmel_off = cfg.offset_w_mel +
                                              (static_cast<uint64_t>(mel0) * n_fft + k0) * 4ULL;
                    st.emit_dma_tensor(make_s2l_2d(32u, 32u, n_fft, DmaFormat::Fp32,
                                                   cfg.tag_w, wmel_off, addr_wmel));
                    Mm2Desc mm;
                    mm.tsk_eu_typ = Mm2EuType::NT;
                    mm.opt_opd0_prec = TiuPrec::Fp32;
                    mm.opt_opd1_prec = TiuPrec::Fp32;
                    mm.opt_opd2_prec = TiuPrec::Fp32;
                    mm.opt_res0_prec = TiuPrec::Fp32;
                    mm.opt_opd2_const = 1;
                    mm.opt_res_add = (kb > 0) ? 1u : 0u;
                    mm.res0_c = static_cast<uint16_t>(mt);
                    mm.res0_w = 32u;
                    mm.opd1_c = 32u;
                    mm.opd1_w = 32u;
                    mm.opd0_addr = addr_re;
                    mm.opd1_addr = addr_wmel;
                    mm.res0_addr = addr_mel_base + mb * sz_32;
                    st.emit_mm2(mm);
                }
            }

            // Apply scale/bias and store [mt, n_mel] F32
            for (uint32_t mb = 0; mb < n_mel_blks; ++mb) {
                const uint32_t addr_mb = addr_mel_base + mb * sz_32;
                if (cfg.scale != 1.0f) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, mt, 32u, addr_mb, addr_mb, f32_bits(cfg.scale));
                }
                if (cfg.bias != 0.0f) {
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, mt, 32u, addr_mb, addr_mb, f32_bits(cfg.bias));
                }
                const uint64_t out_off = cfg.offset_out +
                                         (static_cast<uint64_t>(m0) * n_mel + mb * 32u) * 4ULL;
                st.emit_dma_tensor(make_l2s_2d(mt, 32u, n_mel, DmaFormat::Fp32, addr_mb, cfg.tag_out, out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
}

std::vector<float> cpu_ref_chunked_local_rpe_attn(
    const float* q, const float* k, const float* v,
    const float* p_rel, const float* kq_mask,
    const float* state_in_k, const float* state_in_v,
    const float* q_dim_scale, const float* k_dim_scale,
    uint32_t S_pos, uint32_t n_heads, uint32_t head_dim,
    uint32_t chunk_size, uint32_t max_past,
    float q_scale, float k_scale, float softcap,
    std::vector<float>* out_state_k,
    std::vector<float>* out_state_v) {
    const uint32_t H = n_heads * head_dim;
    const uint32_t C = chunk_size;
    const uint32_t P = max_past;
    const uint32_t S_ctx = C + P;
    const uint32_t R = P + 1u;
    const uint32_t B = div_up(S_pos, C);
    const uint32_t head_rows = B * C + P;

    std::vector<float> k_hm(static_cast<size_t>(n_heads) * head_rows * head_dim, 0.0f);
    std::vector<float> v_hm(static_cast<size_t>(n_heads) * head_rows * head_dim, 0.0f);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t r = 0; r < P; ++r) {
            if (state_in_k) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    k_hm[(static_cast<size_t>(h) * head_rows + r) * head_dim + d] =
                        state_in_k[static_cast<size_t>(r) * H + h * head_dim + d];
                }
            }
            if (state_in_v) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    v_hm[(static_cast<size_t>(h) * head_rows + r) * head_dim + d] =
                        state_in_v[static_cast<size_t>(r) * H + h * head_dim + d];
                }
            }
        }
        for (uint32_t t = 0; t < S_pos; ++t) {
            for (uint32_t d = 0; d < head_dim; ++d) {
                float kv = k[static_cast<size_t>(t) * H + h * head_dim + d] * k_scale;
                if (k_dim_scale) kv *= k_dim_scale[d];
                k_hm[(static_cast<size_t>(h) * head_rows + P + t) * head_dim + d] = kv;
                v_hm[(static_cast<size_t>(h) * head_rows + P + t) * head_dim + d] =
                    v[static_cast<size_t>(t) * H + h * head_dim + d];
            }
        }
    }
    if (out_state_k) {
        out_state_k->assign(static_cast<size_t>(P) * H, 0.0f);
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t r = 0; r < P; ++r) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    (*out_state_k)[static_cast<size_t>(r) * H + h * head_dim + d] =
                        k_hm[(static_cast<size_t>(h) * head_rows + S_pos + r) * head_dim + d];
                }
            }
        }
    }
    if (out_state_v) {
        out_state_v->assign(static_cast<size_t>(P) * H, 0.0f);
        for (uint32_t h = 0; h < n_heads; ++h) {
            for (uint32_t r = 0; r < P; ++r) {
                for (uint32_t d = 0; d < head_dim; ++d) {
                    (*out_state_v)[static_cast<size_t>(r) * H + h * head_dim + d] =
                        v_hm[(static_cast<size_t>(h) * head_rows + S_pos + r) * head_dim + d];
                }
            }
        }
    }

    std::vector<float> out(static_cast<size_t>(S_pos) * H, 0.0f);
    std::vector<float> scores(S_ctx);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t cur_c = std::min(C, S_pos - b * C);
            for (uint32_t r = 0; r < cur_c; ++r) {
                const uint32_t t = b * C + r;
                float mx = -1e30f;
                for (uint32_t s = 0; s < S_ctx; ++s) {
                    double dot = 0.0;
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        float qv = q[static_cast<size_t>(t) * H + h * head_dim + d] * q_scale;
                        if (q_dim_scale) qv *= q_dim_scale[d];
                        dot += static_cast<double>(qv) *
                               static_cast<double>(k_hm[(static_cast<size_t>(h) * head_rows + b * C + s) * head_dim + d]);
                    }
                    if (p_rel && s >= r && (s - r) < R) {
                        const uint32_t rel_idx = s - r;
                        double rdot = 0.0;
                        for (uint32_t d = 0; d < head_dim; ++d) {
                            float qv = q[static_cast<size_t>(t) * H + h * head_dim + d] * q_scale;
                            if (q_dim_scale) qv *= q_dim_scale[d];
                            rdot += static_cast<double>(qv) *
                                    static_cast<double>(p_rel[static_cast<size_t>(rel_idx) * H + h * head_dim + d]);
                        }
                        dot += rdot;
                    }
                    float sc = static_cast<float>(dot);
                    if (softcap > 0.0f) {
                        sc = softcap * std::tanh(sc / softcap);
                    }
                    if (kq_mask) {
                        sc += kq_mask[(static_cast<size_t>(b) * C + r) * S_ctx + s];
                    }
                    scores[s] = sc;
                    mx = std::max(mx, sc);
                }
                double sum = 0.0;
                for (uint32_t s = 0; s < S_ctx; ++s) {
                    scores[s] = std::exp(scores[s] - mx);
                    sum += scores[s];
                }
                const float inv_sum = static_cast<float>(1.0 / sum);
                for (uint32_t d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (uint32_t s = 0; s < S_ctx; ++s) {
                        acc += static_cast<double>(scores[s] * inv_sum) *
                               static_cast<double>(v_hm[(static_cast<size_t>(h) * head_rows + b * C + s) * head_dim + d]);
                    }
                    out[static_cast<size_t>(t) * H + h * head_dim + d] = static_cast<float>(acc);
                }
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_relpos_self_attn(
    const float* q, const float* k, const float* v,
    const float* p_rel, const float* pos_bias_u, const float* pos_bias_v,
    const float* key_mask, uint32_t S, uint32_t n_heads, uint32_t head_dim,
    float attn_scale) {
    const uint32_t H = n_heads * head_dim;
    const float scale = (attn_scale > 0.0f) ? attn_scale : (1.0f / std::sqrt(static_cast<float>(head_dim)));
    std::vector<float> out(static_cast<size_t>(S) * H, 0.0f);
    std::vector<float> scores(S);
    for (uint32_t h = 0; h < n_heads; ++h) {
        for (uint32_t i = 0; i < S; ++i) {
            float mx = -1e30f;
            for (uint32_t j = 0; j < S; ++j) {
                const uint32_t p_idx = (S - 1u) - i + j;
                double ac = 0.0;
                double bd = 0.0;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    const float qv = q[static_cast<size_t>(i) * H + h * head_dim + d];
                    const float qu = qv + (pos_bias_u ? pos_bias_u[static_cast<size_t>(h) * head_dim + d] : 0.0f);
                    const float qvp = qv + (pos_bias_v ? pos_bias_v[static_cast<size_t>(h) * head_dim + d] : 0.0f);
                    ac += static_cast<double>(qu) *
                          static_cast<double>(k[static_cast<size_t>(j) * H + h * head_dim + d]);
                    bd += static_cast<double>(qvp) *
                          static_cast<double>(p_rel[static_cast<size_t>(p_idx) * H + h * head_dim + d]);
                }
                float sc = static_cast<float>(ac + bd) * scale;
                if (key_mask) sc += key_mask[j];
                scores[j] = sc;
                mx = std::max(mx, sc);
            }
            double sum = 0.0;
            for (uint32_t j = 0; j < S; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum += scores[j];
            }
            const float inv = static_cast<float>(1.0 / sum);
            for (uint32_t d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (uint32_t j = 0; j < S; ++j) {
                    acc += static_cast<double>(scores[j] * inv) *
                           static_cast<double>(v[static_cast<size_t>(j) * H + h * head_dim + d]);
                }
                out[static_cast<size_t>(i) * H + h * head_dim + d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

// ============================================================================
// 13. AttnRes Weighted Source Mix (1/2/4-Core)
// ============================================================================
uint32_t emit_attnres_mix_4core(MultiCoreCmdBuffer& cmd_buf, const AttnResMixConfig& cfg) {
    if (cfg.M == 0 || cfg.H == 0 || (cfg.H % 16u) != 0 ||
        cfg.n_sources == 0 || cfg.n_sources > 32u ||
        cfg.n_queries == 0 || cfg.query_idx >= cfg.n_queries) {
        throw std::invalid_argument("AttnResMixConfig: invalid dimensions");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t col_start[kCoreNum], col_len[kCoreNum];
    split_range_across_cores(cfg.H, num_cores, 16u, col_start, col_len);
    const uint32_t max_col = *std::max_element(col_len, col_len + num_cores);
    const uint32_t tc_cap = std::min<uint32_t>(std::max<uint32_t>(max_col, 16u), 256u);
    const uint32_t tm_cap = std::min<uint32_t>(cfg.M, 16u);
    const uint32_t S = cfg.n_sources;

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t sc_bf_addr = alloc(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Bf16));
    const uint32_t sc_f32_sz = align64(lmem_tensor_bytes(tm_cap, 1u, TiuPrec::Fp32));
    const uint32_t sc_arr_base = alloc(S * sc_f32_sz);
    const uint32_t max_addr = alloc(sc_f32_sz);
    const uint32_t sum_addr = alloc(sc_f32_sz);
    const uint32_t inv_addr = alloc(sc_f32_sz);
    const uint32_t exp_t0 = alloc(sc_f32_sz);
    const uint32_t exp_t1 = alloc(sc_f32_sz);
    const uint32_t exp_t2 = alloc(sc_f32_sz);
    const uint32_t src_bf_addr = alloc(lmem_tensor_bytes(tm_cap, tc_cap, TiuPrec::Bf16));
    const uint32_t src_f32_addr = alloc(lmem_tensor_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
    const uint32_t acc_f32_addr = alloc(lmem_tensor_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
    const uint32_t out_bf_addr = alloc(lmem_tensor_bytes(tm_cap, tc_cap, TiuPrec::Bf16));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLmemSize) {
        throw std::runtime_error("emit_attnres_mix_4core: LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t c0 = col_start[c];
        const uint32_t clen = col_len[c];
        if (clen == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t m0 = 0; m0 < cfg.M; m0 += tm_cap) {
            const uint32_t tm = std::min(tm_cap, cfg.M - m0);
            // 1. Load scores[s][m0..m0+tm, query_idx] and compute exact FP32 softmax over s = 0..S-1
            for (uint32_t s = 0; s < S; ++s) {
                const uint64_t sc_off = cfg.offset_scores_base +
                                        static_cast<uint64_t>(s) * cfg.scores_src_stride +
                                        (static_cast<uint64_t>(m0) * cfg.n_queries + cfg.query_idx) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, 1u, cfg.n_queries, DmaFormat::Bf16,
                                               cfg.tag_act, sc_off, sc_bf_addr));
                const uint32_t dst_s = sc_arr_base + s * sc_f32_sz;
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, 1u, dst_s, sc_bf_addr);
                if (s == 0u) {
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, max_addr, dst_s, 0u);
                } else {
                    emit_ar_bin(st, ArEuType::Max, TiuPrec::Fp32, tm, 1u, max_addr, max_addr, dst_s);
                }
            }
            for (uint32_t s = 0; s < S; ++s) {
                const uint32_t dst_s = sc_arr_base + s * sc_f32_sz;
                emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, tm, 1u, dst_s, dst_s, max_addr);
                emit_lmem_fp32_exp(st, tm, 1u, dst_s, dst_s, exp_t0, exp_t1, exp_t2);
                if (s == 0u) {
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, sum_addr, dst_s, 0u);
                } else {
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, 1u, sum_addr, sum_addr, dst_s);
                }
            }
            emit_rcp_pos_fp32(st, tm, 1u, inv_addr, sum_addr);
            for (uint32_t s = 0; s < S; ++s) {
                const uint32_t dst_s = sc_arr_base + s * sc_f32_sz;
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, 1u, dst_s, dst_s, inv_addr);
            }

            // 2. Weighted sum over sources[s][m0..m0+tm, col..col+tc]
            for (uint32_t col = 0; col < clen; col += tc_cap) {
                const uint32_t tc = std::min(tc_cap, clen - col);
                for (uint32_t s = 0; s < S; ++s) {
                    const uint64_t s_off = cfg.offset_sources_base +
                                           static_cast<uint64_t>(s) * cfg.sources_src_stride +
                                           (static_cast<uint64_t>(m0) * cfg.H + c0 + col) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, tc, cfg.H, DmaFormat::Bf16,
                                                   cfg.tag_act, s_off, src_bf_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tc, src_f32_addr, src_bf_addr);
                    const uint32_t w_s = sc_arr_base + s * sc_f32_sz;
                    if (s == 0u) {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, tc,
                                        acc_f32_addr, src_f32_addr, w_s);
                    } else {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tm, tc,
                                        src_f32_addr, src_f32_addr, w_s);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tc,
                                    acc_f32_addr, acc_f32_addr, src_f32_addr);
                    }
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tc, out_bf_addr, acc_f32_addr);
                const uint64_t o_off = cfg.offset_out +
                                       (static_cast<uint64_t>(m0) * cfg.H + c0 + col) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(tm, tc, cfg.H, DmaFormat::Bf16,
                                               out_bf_addr, cfg.tag_act, o_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 14. Fused Unrolled LSTM Sequence (1/2/4-Core, BF16 W_hh, 1 Launch for T steps)
// ============================================================================
uint32_t emit_lstm_seq_bf16_4core(MultiCoreCmdBuffer& cmd_buf, const LstmSeqBf16Config& cfg) {
    if (cfg.T == 0 || cfg.H == 0 || (cfg.H % 16u) != 0) {
        throw std::invalid_argument("LstmSeqBf16Config: T > 0 and H multiple of 16 required");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t H = cfg.H;
    const uint32_t out_stride = (cfg.out_row_stride > 0u) ? cfg.out_row_stride : H;

    uint32_t h_start[kCoreNum], h_len[kCoreNum];
    split_range_across_cores(H, num_cores, 16u, h_start, h_len);
    const uint32_t max_hl = *std::max_element(h_len, h_len + num_cores);
    const uint32_t tn_cap = std::min<uint32_t>(std::max<uint32_t>(max_hl, 16u), kNpuNum);

    // Check if all 4 gate slices of W_hh fit pinned inside LMEM (zero weight DDR reads for all T steps!)
    const uint32_t w_tile_bytes = align64(lmem_tensor_bytes(tn_cap, H, TiuPrec::Bf16));
    const bool pin_whh = (max_hl <= tn_cap) && (4u * w_tile_bytes <= 160u * 1024u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t h_prev_bf = alloc(lmem_tensor_bytes(1u, H, TiuPrec::Bf16));
    const uint32_t tile_bf_sz = align64(lmem_tensor_bytes(1u, tn_cap, TiuPrec::Bf16));
    const uint32_t tile_f32_sz = align64(lmem_tensor_bytes(1u, tn_cap, TiuPrec::Fp32));
    const uint32_t px_bf_addr = alloc(tile_bf_sz);
    const uint32_t px_f32_addr = alloc(tile_f32_sz);
    const uint32_t c_prev_bf = alloc(tile_bf_sz);
    const uint32_t c_prev_f32 = alloc(tile_f32_sz);
    const uint32_t h_sl_bf = alloc(tile_bf_sz);
    const uint32_t h_sl_f32 = alloc(tile_f32_sz);
    uint32_t gate_f32[4];
    for (int g = 0; g < 4; ++g) gate_f32[g] = alloc(tile_f32_sz);
    const uint32_t c_new_f32 = alloc(tile_f32_sz);
    const uint32_t h_new_f32 = alloc(tile_f32_sz);
    const uint32_t out_bf_addr = alloc(tile_bf_sz);
    const uint32_t mask_f32 = alloc(lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32));
    const uint32_t inv_mask_f32 = alloc(lmem_tensor_bytes(1u, 1u, TiuPrec::Fp32));
    const uint32_t t0 = alloc(tile_f32_sz);
    const uint32_t t1 = alloc(tile_f32_sz);
    const uint32_t t2 = alloc(tile_f32_sz);
    const uint32_t t3 = alloc(tile_f32_sz);
    uint32_t w_addr[4];
    if (pin_whh) {
        for (int g = 0; g < 4; ++g) w_addr[g] = alloc(w_tile_bytes);
    } else {
        w_addr[0] = alloc(w_tile_bytes);
        w_addr[1] = w_addr[2] = w_addr[3] = w_addr[0];
    }
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLmemSize) {
        throw std::runtime_error("emit_lstm_seq_bf16_4core: LMEM overflow");
    }

    // Preload pinned W_hh once per core before the T-step recurrence loop
    if (pin_whh) {
        for (uint32_t c = 0; c < num_cores; ++c) {
            if (h_len[c] == 0) continue;
            auto& st = cmd_buf.core(c);
            for (uint32_t g = 0; g < 4u; ++g) {
                const uint64_t w_off = cfg.offset_w_hh +
                                       static_cast<uint64_t>(g * H + h_start[c]) * H * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(h_len[c], H, H, DmaFormat::Bf16,
                                               cfg.tag_weight, w_off, w_addr[g]));
            }
        }
    }

    const uint16_t step_msg_base = cfg.barrier_msg_id;
    for (uint32_t step = 0; step < cfg.T; ++step) {
        const uint32_t t = cfg.reverse ? (cfg.T - 1u - step) : step;
        const uint32_t t_prev = cfg.reverse ? (t + 1u) : (t - 1u);
        const uint16_t step_msg = static_cast<uint16_t>(0x18u + ((step_msg_base - 0x18u + step) % 14u));

        // Avoid WAR race on in-place offset_h_state across cores:
        //   step == 0 reads initial h0 from offset_h_state (read-only during step 0);
        //   step > 0  reads h_{step-1} from out_seq[t_prev] (written before previous barrier).
        //   Every step writes h_new to out_seq[t] (disjoint row).
        //   For T > 1, step == T-1 also writes offset_h_state (safe after >= 1 barrier);
        //   for T == 1, a post-barrier copy updates offset_h_state below.
        const uint64_t h_read_off = (step == 0u)
            ? cfg.offset_h_state
            : (cfg.offset_out_seq + (static_cast<uint64_t>(t_prev) * out_stride + cfg.out_col_offset) * 2ULL);
        const uint32_t h_read_stride = (step == 0u) ? H : out_stride;

        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t c0 = h_start[c];
            const uint32_t clen = h_len[c];
            if (clen == 0) continue;
            auto& st = cmd_buf.core(c);

            // Load full h_prev[1, H] BF16
            st.emit_dma_tensor(make_s2l_2d(1u, H, h_read_stride, DmaFormat::Bf16,
                                           cfg.tag_act, h_read_off, h_prev_bf));
            if (cfg.has_valid_mask) {
                st.emit_dma_tensor(make_s2l_2d(1u, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_mask,
                                               cfg.offset_valid_mask + static_cast<uint64_t>(t) * 4ULL,
                                               mask_f32));
                if (cfg.preserve_inactive_state) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, 1u, 1u, inv_mask_f32, mask_f32, f32_bits(-1.0f));
                    emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, 1u, 1u, inv_mask_f32, inv_mask_f32, f32_bits(1.0f));
                }
            }

            for (uint32_t hs = 0; hs < clen; hs += tn_cap) {
                const uint32_t tn = std::min(tn_cap, clen - hs);
                const uint32_t h_idx = c0 + hs;

                // Load c_prev slice [1, tn]
                st.emit_dma_tensor(make_s2l_2d(1u, tn, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_c_state + static_cast<uint64_t>(h_idx) * 2ULL,
                                               c_prev_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, tn, c_prev_f32, c_prev_bf);

                if (cfg.has_valid_mask && cfg.preserve_inactive_state) {
                    st.emit_dma_tensor(make_s2l_2d(1u, tn, h_read_stride, DmaFormat::Bf16,
                                                   cfg.tag_act, h_read_off + static_cast<uint64_t>(h_idx) * 2ULL,
                                                   h_sl_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, tn, h_sl_f32, h_sl_bf);
                }

                // Compute 4 gates: g_k = W_hh[k*H+h_idx..+tn] @ h_prev + proj_x[t, k*H+h_idx..+tn]
                for (uint32_t g = 0; g < 4u; ++g) {
                    if (!pin_whh) {
                        const uint64_t w_off = cfg.offset_w_hh +
                                               static_cast<uint64_t>(g * H + h_idx) * H * 2ULL;
                        st.emit_dma_tensor(make_s2l_2d(tn, H, H, DmaFormat::Bf16,
                                                       cfg.tag_weight, w_off, w_addr[0]));
                    }
                    st.emit_mm2(make_mm2(Mm2EuType::NT, 1u, tn, tn, H,
                                         h_prev_bf, w_addr[g], gate_f32[g], TiuPrec::Fp32, false));
                    const uint64_t px_off = cfg.offset_proj_x +
                                            (static_cast<uint64_t>(t) * (4u * H) + g * H + h_idx) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(1u, tn, 4u * H, DmaFormat::Bf16,
                                                   cfg.tag_act, px_off, px_bf_addr));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1u, tn, px_f32_addr, px_bf_addr);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, tn, gate_f32[g], gate_f32[g], px_f32_addr);
                }

                // Activations: i=sig(g0), f=sig(g1), cand=tanh(g2), o=sig(g3)
                emit_lmem_fp32_sigmoid(st, 1u, tn, gate_f32[0], gate_f32[0], t0, t1, t2, t3);
                emit_lmem_fp32_sigmoid(st, 1u, tn, gate_f32[1], gate_f32[1], t0, t1, t2, t3);
                emit_lmem_fp32_tanh(st, 1u, tn, gate_f32[2], gate_f32[2], t0, t1, t2, t3);
                emit_lmem_fp32_sigmoid(st, 1u, tn, gate_f32[3], gate_f32[3], t0, t1, t2, t3);

                // c_new = f * c_prev + i * cand
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, c_new_f32, gate_f32[1], c_prev_f32);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, t0, gate_f32[0], gate_f32[2]);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, tn, c_new_f32, c_new_f32, t0);

                // h_new = o * tanh(c_new)
                emit_lmem_fp32_tanh(st, 1u, tn, c_new_f32, h_new_f32, t0, t1, t2, t3);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, h_new_f32, gate_f32[3], h_new_f32);

                if (cfg.has_valid_mask) {
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, h_new_f32, h_new_f32, mask_f32);
                    emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, c_new_f32, c_new_f32, mask_f32);
                    if (cfg.preserve_inactive_state) {
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, t0, h_sl_f32, inv_mask_f32);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, tn, h_new_f32, h_new_f32, t0);
                        emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, 1u, tn, t0, c_prev_f32, inv_mask_f32);
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, 1u, tn, c_new_f32, c_new_f32, t0);
                    }
                }

                // Store updated c_state and out_seq[t] (and h_state on final step when T > 1)
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, tn, out_bf_addr, c_new_f32);
                st.emit_dma_tensor(make_l2s_2d(1u, tn, H, DmaFormat::Bf16,
                                               out_bf_addr, cfg.tag_act,
                                               cfg.offset_c_state + static_cast<uint64_t>(h_idx) * 2ULL));

                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, tn, out_bf_addr, h_new_f32);
                const uint64_t seq_off = cfg.offset_out_seq +
                                         (static_cast<uint64_t>(t) * out_stride + cfg.out_col_offset + h_idx) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(1u, tn, out_stride, DmaFormat::Bf16,
                                               out_bf_addr, cfg.tag_act, seq_off));
                if (cfg.T > 1u && step + 1u == cfg.T) {
                    st.emit_dma_tensor(make_l2s_2d(1u, tn, H, DmaFormat::Bf16,
                                                   out_bf_addr, cfg.tag_act,
                                                   cfg.offset_h_state + static_cast<uint64_t>(h_idx) * 2ULL));
                }
            }
        }
        // Synchronize all cores so step+1 reads the full updated out_seq[t]
        if (step + 1u < cfg.T || cfg.emit_end_barrier || cfg.T == 1u) {
            cmd_buf.emit_all_cores_barrier(step_msg);
        }
    }
    if (cfg.T == 1u) {
        for (uint32_t c = 0; c < num_cores; ++c) {
            const uint32_t c0 = h_start[c];
            const uint32_t clen = h_len[c];
            if (clen == 0) continue;
            auto& st = cmd_buf.core(c);
            for (uint32_t hs = 0; hs < clen; hs += tn_cap) {
                const uint32_t tn = std::min(tn_cap, clen - hs);
                const uint32_t h_idx = c0 + hs;
                const uint64_t seq_off = cfg.offset_out_seq +
                                         static_cast<uint64_t>(cfg.out_col_offset + h_idx) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(1u, tn, out_stride, DmaFormat::Bf16,
                                               cfg.tag_act, seq_off, out_bf_addr));
                st.emit_dma_tensor(make_l2s_2d(1u, tn, H, DmaFormat::Bf16,
                                               out_bf_addr, cfg.tag_act,
                                               cfg.offset_h_state + static_cast<uint64_t>(h_idx) * 2ULL));
            }
        }
        if (cfg.emit_end_barrier) {
            const uint16_t end_msg = static_cast<uint16_t>(0x18u + ((step_msg_base - 0x18u + 1u) % 14u));
            cmd_buf.emit_all_cores_barrier(end_msg);
        }
    }
    return peak_lmem;
}

// ============================================================================
// 15. 1D InstanceNorm + Per-Channel Affine (AdaIN, 1/2/4-Core, [C, T] BF16)
// ============================================================================
uint32_t emit_instance_norm_1d_4core(MultiCoreCmdBuffer& cmd_buf, const InstanceNorm1dAffineConfig& cfg) {
    if (cfg.C == 0 || cfg.T == 0) {
        throw std::invalid_argument("InstanceNorm1dAffineConfig: C > 0 and T > 0 required");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t c_start[kCoreNum], c_len[kCoreNum];
    split_range_across_cores(cfg.C, num_cores, 1u, c_start, c_len);

    const uint32_t max_cl = *std::max_element(c_len, c_len + num_cores);
    const uint32_t tc_cap = std::min<uint32_t>(std::max<uint32_t>(max_cl, 1u), kNpuNum);
    // Choose time chunk tw so LMEM stays well under 160 KB
    uint32_t tw_cap = std::min<uint32_t>(cfg.T, 512u);
    auto calc_lmem = [&](uint32_t tc, uint32_t tw) {
        const uint32_t x_bf = align64(lmem_tensor_bytes(tc, tw, TiuPrec::Bf16));
        const uint32_t x_f32 = align64(lmem_tensor_bytes(tc, tw, TiuPrec::Fp32));
        const uint32_t sc_f32 = align64(lmem_tensor_bytes(tc, 1u, TiuPrec::Fp32));
        const uint32_t m_f32 = align64(lmem_tensor_bytes(1u, tw, TiuPrec::Fp32));
        const uint32_t mb_f32 = align64(lmem_tensor_bytes(tc, tw, TiuPrec::Fp32));
        return x_bf + 2u * x_f32 + 6u * sc_f32 + (cfg.has_mask ? (2u * m_f32 + mb_f32) : 0u);
    };
    while (tw_cap > 32u && calc_lmem(tc_cap, tw_cap) > 180u * 1024u) {
        tw_cap /= 2u;
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf_addr = alloc(lmem_tensor_bytes(tc_cap, tw_cap, TiuPrec::Bf16));
    const uint32_t x_f32_addr = alloc(lmem_tensor_bytes(tc_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t tmp_f32_addr = alloc(lmem_tensor_bytes(tc_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t sc_sz = align64(lmem_tensor_bytes(tc_cap, 1u, TiuPrec::Fp32));
    const uint32_t mean_addr = alloc(sc_sz);
    const uint32_t var_addr = alloc(sc_sz);
    const uint32_t part_addr = alloc(sc_sz);
    const uint32_t inv_std_addr = alloc(sc_sz);
    const uint32_t gamma_addr = alloc(sc_sz);
    const uint32_t beta_addr = alloc(sc_sz);
    const uint32_t keep_row_addr = cfg.has_mask ? alloc(lmem_tensor_bytes(1u, tw_cap, TiuPrec::Fp32)) : 0u;
    const uint32_t norm_row_addr = cfg.has_mask ? alloc(lmem_tensor_bytes(1u, tw_cap, TiuPrec::Fp32)) : 0u;
    const uint32_t mask_bc_addr = cfg.has_mask ? alloc(lmem_tensor_bytes(tc_cap, tw_cap, TiuPrec::Fp32)) : 0u;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLmemSize) {
        throw std::runtime_error("emit_instance_norm_1d_4core: LMEM overflow");
    }

    const float inv_T = 1.0f / static_cast<float>(cfg.T);

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t c0 = c_start[c];
        const uint32_t clen = c_len[c];
        if (clen == 0) continue;
        auto& st = cmd_buf.core(c);

        for (uint32_t ch = 0; ch < clen; ch += tc_cap) {
            const uint32_t tc = std::min(tc_cap, clen - ch);
            const uint32_t ch_abs = c0 + ch;

            // Load gamma[tc] & beta[tc]
            if (cfg.gamma_beta_bf16) {
                st.emit_dma_tensor(make_s2l_2d(tc, 1u, 1u, DmaFormat::Bf16,
                                               cfg.tag_params, cfg.offset_gamma + static_cast<uint64_t>(ch_abs) * 2ULL,
                                               x_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, 1u, gamma_addr, x_bf_addr);
                st.emit_dma_tensor(make_s2l_2d(tc, 1u, 1u, DmaFormat::Bf16,
                                               cfg.tag_params, cfg.offset_beta + static_cast<uint64_t>(ch_abs) * 2ULL,
                                               x_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, 1u, beta_addr, x_bf_addr);
            } else {
                st.emit_dma_tensor(make_s2l_2d(tc, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_params, cfg.offset_gamma + static_cast<uint64_t>(ch_abs) * 4ULL,
                                               gamma_addr));
                st.emit_dma_tensor(make_s2l_2d(tc, 1u, 1u, DmaFormat::Fp32,
                                               cfg.tag_params, cfg.offset_beta + static_cast<uint64_t>(ch_abs) * 4ULL,
                                               beta_addr));
            }

            // Pass 1: mean_c = (1/T) * sum_t(x[c,t] * (has_mask ? norm[t] : 1))
            emit_ar_zero_f32(st, tc, 1u, mean_addr);
            for (uint32_t t0 = 0; t0 < cfg.T; t0 += tw_cap) {
                const uint32_t tw = std::min(tw_cap, cfg.T - t0);
                const uint64_t x_off = cfg.offset_in +
                                       (static_cast<uint64_t>(ch_abs) * cfg.T + t0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tc, tw, cfg.T, DmaFormat::Bf16, cfg.tag_in, x_off, x_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, tw, x_f32_addr, x_bf_addr);
                if (cfg.has_mask) {
                    st.emit_dma_tensor(make_s2l_2d(1u, tw, cfg.T, DmaFormat::Fp32,
                                                   cfg.tag_params, cfg.offset_norm + static_cast<uint64_t>(t0) * 4ULL,
                                                   norm_row_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, tw, mask_bc_addr, norm_row_addr);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tc, tw, x_f32_addr, x_f32_addr, mask_bc_addr);
                }
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tc, tw, part_addr, x_f32_addr);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1u, mean_addr, mean_addr, part_addr);
            }
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1u, mean_addr, mean_addr, f32_bits(inv_T));

            // Pass 2: var_c = (1/T) * sum_t((x[c,t] - mean_c)^2 * (has_mask ? norm[t] : 1))
            emit_ar_zero_f32(st, tc, 1u, var_addr);
            for (uint32_t t0 = 0; t0 < cfg.T; t0 += tw_cap) {
                const uint32_t tw = std::min(tw_cap, cfg.T - t0);
                const uint64_t x_off = cfg.offset_in +
                                       (static_cast<uint64_t>(ch_abs) * cfg.T + t0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tc, tw, cfg.T, DmaFormat::Bf16, cfg.tag_in, x_off, x_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, tw, x_f32_addr, x_bf_addr);
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, tc, tw, x_f32_addr, x_f32_addr, mean_addr);
                emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tc, tw, tmp_f32_addr, x_f32_addr, x_f32_addr);
                if (cfg.has_mask) {
                    st.emit_dma_tensor(make_s2l_2d(1u, tw, cfg.T, DmaFormat::Fp32,
                                                   cfg.tag_params, cfg.offset_norm + static_cast<uint64_t>(t0) * 4ULL,
                                                   norm_row_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, tw, mask_bc_addr, norm_row_addr);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tc, tw, tmp_f32_addr, tmp_f32_addr, mask_bc_addr);
                }
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tc, tw, part_addr, tmp_f32_addr);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1u, var_addr, var_addr, part_addr);
            }
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1u, var_addr, var_addr, f32_bits(inv_T));
            emit_ar_const(st, ArEuType::Add, TiuPrec::Fp32, tc, 1u, var_addr, var_addr, f32_bits(cfg.eps));
            {
                SfuDesc sf;
                sf.tsk_eu_typ = SfuEuType::Rsqrt;
                sf.opt_res0_prec = TiuPrec::Fp32;
                sf.opt_opd0_prec = TiuPrec::Fp32;
                sf.opd2_n_str = 2; // 3 NR iterations
                sf.res0_n = 1;
                sf.res0_c = static_cast<uint16_t>(tc);
                sf.res0_h = 1;
                sf.res0_w = 1;
                sf.res0_addr = inv_std_addr;
                sf.opd0_addr = var_addr;
                st.emit_sfu(sf);
            }

            // Pass 3: normalize + affine (+ mask keep) and store
            // Combine scale = inv_std * gamma
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1u, inv_std_addr, inv_std_addr, gamma_addr);
            for (uint32_t t0 = 0; t0 < cfg.T; t0 += tw_cap) {
                const uint32_t tw = std::min(tw_cap, cfg.T - t0);
                const uint64_t x_off = cfg.offset_in +
                                       (static_cast<uint64_t>(ch_abs) * cfg.T + t0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tc, tw, cfg.T, DmaFormat::Bf16, cfg.tag_in, x_off, x_bf_addr));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, tw, x_f32_addr, x_bf_addr);
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, tc, tw, x_f32_addr, x_f32_addr, mean_addr);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, tc, tw, x_f32_addr, x_f32_addr, inv_std_addr);
                emit_ar_bcast_w(st, ArEuType::Add, TiuPrec::Fp32, tc, tw, x_f32_addr, x_f32_addr, beta_addr);
                if (cfg.has_mask) {
                    st.emit_dma_tensor(make_s2l_2d(1u, tw, cfg.T, DmaFormat::Fp32,
                                                   cfg.tag_params, cfg.offset_keep + static_cast<uint64_t>(t0) * 4ULL,
                                                   keep_row_addr));
                    emit_lane_bcast(st, TiuPrec::Fp32, tw, mask_bc_addr, keep_row_addr);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tc, tw, x_f32_addr, x_f32_addr, mask_bc_addr);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, tw, x_bf_addr, x_f32_addr);
                const uint64_t o_off = cfg.offset_out +
                                       (static_cast<uint64_t>(ch_abs) * cfg.T + t0) * 2ULL;
                st.emit_dma_tensor(make_l2s_2d(tc, tw, cfg.T, DmaFormat::Bf16, x_bf_addr, cfg.tag_out, o_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 16. Elementwise LeakyReLU (1/2/4-Core, [M, N] BF16, FP32 internal)
// ============================================================================
uint32_t emit_leaky_relu_4core(MultiCoreCmdBuffer& cmd_buf, const LeakyReluConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0) {
        throw std::invalid_argument("LeakyReluConfig: M > 0 and N > 0 required");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum], r_len[kCoreNum];
    split_range_across_cores(cfg.M, num_cores, 1u, r_start, r_len);
    const uint32_t max_rl = *std::max_element(r_len, r_len + num_cores);
    const uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(max_rl, 1u), kNpuNum);
    uint32_t tn_cap = std::min<uint32_t>(cfg.N, 512u);
    auto calc_lmem = [&](uint32_t tm, uint32_t tn) {
        return align64(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16)) +
               3u * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32));
    };
    while (tn_cap > 32u && calc_lmem(tm_cap, tn_cap) > 180u * 1024u) {
        tn_cap /= 2u;
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16));
    const uint32_t x_f32 = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
    const uint32_t pos_f32 = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
    const uint32_t neg_f32 = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLmemSize) {
        throw std::runtime_error("emit_leaky_relu_4core: LMEM overflow");
    }

    const uint32_t slope_bits = f32_bits(cfg.negative_slope);
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t r0 = r_start[c];
        const uint32_t rlen = r_len[c];
        if (rlen == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t r = 0; r < rlen; r += tm_cap) {
            const uint32_t tm = std::min(tm_cap, rlen - r);
            for (uint32_t col = 0; col < cfg.N; col += tn_cap) {
                const uint32_t tn = std::min(tn_cap, cfg.N - col);
                const uint64_t off_el = static_cast<uint64_t>(r0 + r) * cfg.N + col;
                st.emit_dma_tensor(make_s2l_2d(tm, tn, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + off_el * 2ULL, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tn, x_f32, x_bf);
                emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tn, pos_f32, x_f32, 0u);
                emit_ar_const(st, ArEuType::Min, TiuPrec::Fp32, tm, tn, neg_f32, x_f32, 0u);
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tm, tn, neg_f32, neg_f32, slope_bits);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tm, tn, pos_f32, pos_f32, neg_f32);
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, x_bf, pos_f32);
                st.emit_dma_tensor(make_l2s_2d(tm, tn, cfg.N, DmaFormat::Bf16,
                                               x_bf, cfg.tag_out, cfg.offset_out + off_el * 2ULL));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 17. Elementwise AudioConvAct (1/2/4-Core, [M, N] BF16, FP32 internal)
// ============================================================================
uint32_t emit_audio_act_4core(MultiCoreCmdBuffer& cmd_buf, const AudioActConfig& cfg) {
    if (cfg.M == 0 || cfg.N == 0) {
        throw std::invalid_argument("AudioActConfig: M > 0 and N > 0 required");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum]{}, r_len[kCoreNum]{};
    split_range_across_cores(cfg.M, num_cores, 1u, r_start, r_len);
    const uint32_t max_rl = *std::max_element(r_len, r_len + num_cores);
    const uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(max_rl, 1u), kNpuNum);
    uint32_t tn_cap = std::min<uint32_t>(cfg.N, 512u);
    auto calc_lmem = [&](uint32_t tm, uint32_t tn) {
        return align64(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16)) +
               6u * align64(lmem_tensor_bytes(tm, tn, TiuPrec::Fp32));
    };
    while (tn_cap > 32u && calc_lmem(tm_cap, tn_cap) > 180u * 1024u) {
        tn_cap /= 2u;
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16));
    const uint32_t x_f32 = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
    uint32_t t[5]{};
    for (int i = 0; i < 5; ++i) t[i] = alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Fp32));
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLmemSize) {
        throw std::runtime_error("emit_audio_act_4core: LMEM overflow");
    }

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t r0 = r_start[c];
        const uint32_t rlen = r_len[c];
        if (rlen == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t r = 0; r < rlen; r += tm_cap) {
            const uint32_t tm = std::min(tm_cap, rlen - r);
            for (uint32_t col = 0; col < cfg.N; col += tn_cap) {
                const uint32_t tn = std::min(tn_cap, cfg.N - col);
                const uint64_t off_el = static_cast<uint64_t>(r0 + r) * cfg.N + col;
                st.emit_dma_tensor(make_s2l_2d(tm, tn, cfg.N, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + off_el * 2ULL, x_bf));
                if (cfg.act != AudioConvAct::None) {
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tn, x_f32, x_bf);
                    emit_audio_conv_act_f32(st, cfg.act, tm, tn, x_f32, x_f32,
                                            t[0], t[1], t[2], t[3], t[4]);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, x_bf, x_f32);
                }
                st.emit_dma_tensor(make_l2s_2d(tm, tn, cfg.N, DmaFormat::Bf16,
                                               x_bf, cfg.tag_out, cfg.offset_out + off_el * 2ULL));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

// ============================================================================
// 18. Generic 1/2/4-Core Strided 2D Copy / F32<->BF16 Cast / Zero-Fill
// ============================================================================
uint32_t emit_cast_copy_2d_4core(MultiCoreCmdBuffer& cmd_buf, const CastCopy2dConfig& cfg) {
    if (cfg.rows == 0 || cfg.cols == 0) {
        throw std::invalid_argument("CastCopy2dConfig: rows > 0 and cols > 0 required");
    }
    const uint32_t src_str = cfg.src_stride ? cfg.src_stride : cfg.cols;
    const uint32_t dst_str = cfg.dst_stride ? cfg.dst_stride : cfg.cols;
    if (src_str < cfg.cols || dst_str < cfg.cols) {
        throw std::invalid_argument("CastCopy2dConfig: stride < cols");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t r_start[kCoreNum]{}, r_len[kCoreNum]{};
    split_range_across_cores(cfg.rows, num_cores, 1u, r_start, r_len);
    const uint32_t max_rl = *std::max_element(r_len, r_len + num_cores);
    const uint32_t tm_cap = std::min<uint32_t>(std::max<uint32_t>(max_rl, 1u), 32u);
    uint32_t tn_cap = std::min<uint32_t>(cfg.cols, 512u);
    const bool need_cast = !cfg.zero_fill && (cfg.src_is_f32 != cfg.dst_is_f32);
    auto calc_lmem = [&](uint32_t tm, uint32_t tn) {
        uint32_t sz = align64(lmem_tensor_bytes(tm, tn, (cfg.src_is_f32 || cfg.dst_is_f32) ? TiuPrec::Fp32 : TiuPrec::Bf16));
        if (need_cast) sz += align64(lmem_tensor_bytes(tm, tn, TiuPrec::Bf16));
        return sz;
    };
    while (tn_cap > 32u && calc_lmem(tm_cap, tn_cap) > 180u * 1024u) {
        tn_cap /= 2u;
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t buf_a = alloc(lmem_tensor_bytes(tm_cap, tn_cap,
                                                   (cfg.src_is_f32 || cfg.dst_is_f32) ? TiuPrec::Fp32 : TiuPrec::Bf16));
    const uint32_t buf_b = need_cast ? alloc(lmem_tensor_bytes(tm_cap, tn_cap, TiuPrec::Bf16)) : buf_a;
    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLmemSize) {
        throw std::runtime_error("emit_cast_copy_2d_4core: LMEM overflow");
    }

    const uint64_t src_eb = cfg.src_is_f32 ? 4ULL : 2ULL;
    const uint64_t dst_eb = cfg.dst_is_f32 ? 4ULL : 2ULL;
    const DmaFormat src_fmt = cfg.src_is_f32 ? DmaFormat::Fp32 : DmaFormat::Bf16;
    const DmaFormat dst_fmt = cfg.dst_is_f32 ? DmaFormat::Fp32 : DmaFormat::Bf16;

    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t r0 = r_start[c];
        const uint32_t rlen = r_len[c];
        if (rlen == 0) continue;
        auto& st = cmd_buf.core(c);
        for (uint32_t r = 0; r < rlen; r += tm_cap) {
            const uint32_t tm = std::min(tm_cap, rlen - r);
            for (uint32_t col = 0; col < cfg.cols; col += tn_cap) {
                const uint32_t tn = std::min(tn_cap, cfg.cols - col);
                const uint64_t d_off = cfg.offset_out +
                    (static_cast<uint64_t>(r0 + r) * dst_str + col) * dst_eb;
                if (cfg.zero_fill) {
                    if (cfg.dst_is_f32) {
                        emit_ar_zero_f32(st, tm, tn, buf_a);
                    } else {
                        emit_ar_zero_f32(st, tm, (tn + 1u) / 2u, buf_a);
                    }
                    st.emit_dma_tensor(make_l2s_2d(tm, tn, dst_str, dst_fmt, buf_a, cfg.tag_out, d_off));
                } else {
                    const uint64_t s_off = cfg.offset_in +
                        (static_cast<uint64_t>(r0 + r) * src_str + col) * src_eb;
                    if (!need_cast) {
                        st.emit_dma_tensor(make_s2l_2d(tm, tn, src_str, src_fmt, cfg.tag_in, s_off, buf_a));
                        st.emit_dma_tensor(make_l2s_2d(tm, tn, dst_str, dst_fmt, buf_a, cfg.tag_out, d_off));
                    } else if (cfg.src_is_f32) {
                        st.emit_dma_tensor(make_s2l_2d(tm, tn, src_str, DmaFormat::Fp32, cfg.tag_in, s_off, buf_a));
                        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tn, buf_b, buf_a);
                        st.emit_dma_tensor(make_l2s_2d(tm, tn, dst_str, DmaFormat::Bf16, buf_b, cfg.tag_out, d_off));
                    } else {
                        st.emit_dma_tensor(make_s2l_2d(tm, tn, src_str, DmaFormat::Bf16, cfg.tag_in, s_off, buf_b));
                        emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tn, buf_a, buf_b);
                        st.emit_dma_tensor(make_l2s_2d(tm, tn, dst_str, DmaFormat::Fp32, buf_a, cfg.tag_out, d_off));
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

std::vector<float> cpu_ref_stft_mel_f32(const float* frames, uint32_t n_frames, uint32_t frame_size_pad,
                                        const float* w_re, const float* w_im, uint32_t n_fft_pad,
                                        const float* w_mel, uint32_t n_mel_pad,
                                        float scale, float bias, bool use_magnitude) {
    std::vector<float> out(static_cast<size_t>(n_frames) * n_mel_pad, 0.0f);
    std::vector<float> pwr(n_fft_pad, 0.0f);
    for (uint32_t m = 0; m < n_frames; ++m) {
        const float* xr = frames + static_cast<size_t>(m) * frame_size_pad;
        for (uint32_t k = 0; k < n_fft_pad; ++k) {
            const float* wr = w_re + static_cast<size_t>(k) * frame_size_pad;
            const float* wi = w_im + static_cast<size_t>(k) * frame_size_pad;
            float re = 0.0f, im = 0.0f;
            for (uint32_t j = 0; j < frame_size_pad; ++j) {
                re += xr[j] * wr[j];
                im += xr[j] * wi[j];
            }
            const float p = re * re + im * im;
            pwr[k] = use_magnitude ? std::sqrt(p) : p;
        }
        float* om = out.data() + static_cast<size_t>(m) * n_mel_pad;
        for (uint32_t b = 0; b < n_mel_pad; ++b) {
            const float* wm = w_mel + static_cast<size_t>(b) * n_fft_pad;
            float acc = 0.0f;
            for (uint32_t k = 0; k < n_fft_pad; ++k) acc += pwr[k] * wm[k];
            om[b] = acc * scale + bias;
        }
    }
    return out;
}

} // namespace cv84x6
