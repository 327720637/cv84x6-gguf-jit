#include "cv84x6/jit_tdnn.hpp"
#include "cv84x6/jit_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6 {

namespace {

inline uint32_t align64(uint32_t v) { return align_up(v, kEuBytes); }

inline uint32_t prec_bytes(TiuPrec p) {
    switch (p) {
        case TiuPrec::Fp32:
        case TiuPrec::Int32: return 4u;
        case TiuPrec::Bf16:
        case TiuPrec::Int16: return 2u;
        default: return 1u;
    }
}

inline uint32_t dma_bytes(DmaFormat f) {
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
    return align_up(w, kEuBytes / prec_bytes(p));
}

inline uint32_t eu_align_dma(uint32_t w, DmaFormat f) {
    return align_up(w, kEuBytes / dma_bytes(f));
}

inline uint32_t lmem_bytes(uint32_t c, uint32_t w, TiuPrec p) {
    const uint32_t slices = div_up(c, kNpuNum);
    const uint32_t stride = eu_align_elems(w, p);
    return align64(slices * stride * prec_bytes(p));
}

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline void partition_balanced(uint32_t total, uint32_t num_cores,
                               uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    const uint32_t base = total / num_cores;
    const uint32_t rem = total % num_cores;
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

inline void partition_blocks_16(uint32_t total, uint32_t num_cores,
                                uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    const uint32_t blocks = total / kNpuNum;
    const uint32_t base = blocks / num_cores;
    const uint32_t rem = blocks % num_cores;
    uint32_t off = 0;
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        if (c < num_cores) {
            out_start[c] = off * kNpuNum;
            out_len[c] = (base + (c < rem ? 1u : 0u)) * kNpuNum;
            off += (base + (c < rem ? 1u : 0u));
        } else {
            out_start[c] = 0;
            out_len[c] = 0;
        }
    }
}

DmaTensorDesc make_s2l_2d(uint32_t c, uint32_t w, uint32_t ddr_stride,
                          DmaFormat fmt, uint8_t tag, uint64_t ddr_off, uint32_t lmem_addr) {
    const uint32_t c_str = eu_align_dma(w, fmt);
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

DmaTensorDesc make_l2s_2d(uint32_t c, uint32_t w, uint32_t ddr_stride,
                          DmaFormat fmt, uint32_t lmem_addr, uint8_t tag, uint64_t ddr_off) {
    const uint32_t c_str = eu_align_dma(w, fmt);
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

void emit_ar_cast(CoreCmdStream& st, TiuPrec dst_p, TiuPrec src_p,
                  uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    ArDesc a;
    a.tsk_eu_typ = ArEuType::Cast;
    a.tsk_opd_num = 1;
    a.opt_res0_prec = dst_p;
    a.opt_opd0_prec = src_p;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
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
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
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
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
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
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
    a.res0_w = static_cast<uint16_t>(w);
    a.res0_addr = dst;
    a.opd0_addr = 0u;
    st.emit_ar(a);
}

void emit_ar_bcast_c(CoreCmdStream& st, ArEuType op, TiuPrec prec,
                     uint32_t c, uint32_t w, uint32_t dst, uint32_t s0, uint32_t s1_lane_bc) {
    ArDesc a;
    a.tsk_eu_typ = op;
    a.tsk_opd_num = 2;
    a.opt_res0_prec = prec;
    a.opt_opd0_prec = prec;
    a.opt_opd1_prec = prec;
    a.short_opd1_str = ShortStride::UserStride;
    a.res0_n = 1;
    a.res0_c = static_cast<uint16_t>(c);
    a.res0_h = 1;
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

void emit_wc_ts_2d(CoreCmdStream& st, TiuPrec prec,
                   uint32_t dst_c, uint32_t dst_w, uint32_t dst_addr, uint32_t src_addr) {
    CwBcDesc d;
    d.tsk_eu_typ = CwBcEuType::WcTs;
    d.opt_res0_prec = prec;
    d.res0_n = 1;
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

void emit_rsqrt_fp32(CoreCmdStream& st, uint32_t c, uint32_t w, uint32_t dst, uint32_t src) {
    SfuDesc s;
    s.tsk_eu_typ = SfuEuType::Rsqrt;
    s.opt_res0_prec = TiuPrec::Fp32;
    s.opt_opd0_prec = TiuPrec::Fp32;
    s.opd2_n_str = 2; // 3 Newton-Raphson iterations
    s.res0_n = 1;
    s.res0_c = static_cast<uint16_t>(c);
    s.res0_w = static_cast<uint16_t>(w);
    s.res0_addr = dst;
    s.opd0_addr = src;
    st.emit_sfu(s);
}

} // namespace

// ============================================================================
// 1. emit_permute_nchw_to_nwch_4core
// ============================================================================

uint32_t emit_permute_nchw_to_nwch_4core(MultiCoreCmdBuffer& cmd_buf, const PermuteNchwToNwchConfig& cfg) {
    if (cfg.N == 0 || cfg.C == 0 || cfg.H == 0 || cfg.W == 0) {
        throw std::invalid_argument("PermuteNchwToNwchConfig: invalid zero dimension");
    }
    const uint32_t num_cores = cmd_buf.num_cores();
    const uint32_t total_nc = cfg.N * cfg.C;
    uint32_t nc_start[kCoreNum] = {0}, nc_len[kCoreNum] = {0};
    partition_balanced(total_nc, num_cores, nc_start, nc_len);

    const uint32_t th_cap = std::min<uint32_t>(cfg.H, 64u);
    const uint32_t tw_cap = std::min<uint32_t>(cfg.W, 64u);
    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_l = alloc(lmem_bytes(th_cap, tw_cap, TiuPrec::Bf16));
    const uint32_t b_l = alloc(lmem_bytes(tw_cap, th_cap, TiuPrec::Bf16));
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_permute_nchw_to_nwch_4core: LMEM overflow");
    }

    const uint32_t out_row_stride = cfg.C * cfg.H;
    for (uint32_t core = 0; core < num_cores; ++core) {
        if (nc_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        for (uint32_t idx = 0; idx < nc_len[core]; ++idx) {
            const uint32_t nc = nc_start[core] + idx;
            const uint32_t n = nc / cfg.C;
            const uint32_t c = nc % cfg.C;
            const uint64_t in_plane_base = static_cast<uint64_t>(nc) * cfg.H * cfg.W * 2ULL;
            const uint64_t out_n_base = static_cast<uint64_t>(n) * cfg.W * out_row_stride * 2ULL;

            for (uint32_t h0 = 0; h0 < cfg.H; h0 += th_cap) {
                const uint32_t th = std::min(th_cap, cfg.H - h0);
                for (uint32_t w0 = 0; w0 < cfg.W; w0 += tw_cap) {
                    const uint32_t tw = std::min(tw_cap, cfg.W - w0);
                    const uint64_t in_off = in_plane_base + (static_cast<uint64_t>(h0) * cfg.W + w0) * 2ULL;
                    const uint64_t out_off = out_n_base +
                        (static_cast<uint64_t>(w0) * out_row_stride + static_cast<uint64_t>(c) * cfg.H + h0) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(th, tw, cfg.W, DmaFormat::Bf16,
                                                   cfg.tag_in, cfg.offset_in + in_off, a_l));
                    emit_wc_ts_2d(st, TiuPrec::Bf16, tw, th, b_l, a_l);
                    st.emit_dma_tensor(make_l2s_2d(tw, th, out_row_stride, DmaFormat::Bf16,
                                                   b_l, cfg.tag_out, cfg.offset_out + out_off));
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
// 2. emit_channel_affine_act_4core
// ============================================================================

uint32_t emit_channel_affine_act_4core(MultiCoreCmdBuffer& cmd_buf, const ChannelAffineActConfig& cfg) {
    if (cfg.T == 0 || cfg.C == 0) {
        throw std::invalid_argument("ChannelAffineActConfig: T and C must be > 0");
    }
    const uint32_t in_stride = (cfg.in_row_stride > 0u) ? cfg.in_row_stride : cfg.C;
    const uint32_t out_stride = (cfg.out_row_stride > 0u) ? cfg.out_row_stride : cfg.C;
    if (in_stride < cfg.C || out_stride < cfg.C) {
        throw std::invalid_argument("ChannelAffineActConfig: stride < C");
    }

    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t t_start[kCoreNum] = {0}, t_len[kCoreNum] = {0};
    partition_balanced(cfg.T, num_cores, t_start, t_len);
    const uint32_t max_t = *std::max_element(t_len, t_len + num_cores);
    if (max_t == 0) return 0;

    const uint32_t tc_cap = std::min<uint32_t>(cfg.C, 256u);
    const uint32_t act_slots = (cfg.act == TdnnActKind::Silu) ? 5u
                             : (cfg.act == TdnnActKind::Sigmoid) ? 4u : 0u;
    auto calc_lmem = [&](uint32_t tm) -> uint32_t {
        uint32_t used = lmem_bytes(tm, tc_cap, TiuPrec::Bf16) +
                        lmem_bytes(tm, tc_cap, TiuPrec::Fp32) +
                        2u * lmem_bytes(1, tc_cap, TiuPrec::Fp32) +
                        2u * lmem_bytes(kNpuNum, tc_cap, TiuPrec::Fp32);
        used += act_slots * lmem_bytes(tm, tc_cap, TiuPrec::Fp32);
        return used;
    };
    uint32_t tm_cap = std::min<uint32_t>(max_t, 64u);
    while (tm_cap > 16u && calc_lmem(tm_cap) > kLaneSize) tm_cap = std::max<uint32_t>(16u, tm_cap / 2u);
    while (tm_cap > 1u && calc_lmem(tm_cap) > kLaneSize) tm_cap = std::max<uint32_t>(1u, tm_cap / 2u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t x_bf = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Bf16));
    const uint32_t x_f  = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
    const uint32_t a0   = alloc(lmem_bytes(1, tc_cap, TiuPrec::Fp32));
    const uint32_t b0   = alloc(lmem_bytes(1, tc_cap, TiuPrec::Fp32));
    const uint32_t a_bc = alloc(lmem_bytes(kNpuNum, tc_cap, TiuPrec::Fp32));
    const uint32_t b_bc = alloc(lmem_bytes(kNpuNum, tc_cap, TiuPrec::Fp32));
    uint32_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    if (act_slots >= 4u) {
        t0 = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
        t1 = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
        t2 = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
        t3 = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
    }
    if (act_slots >= 5u) {
        t4 = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
    }
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_channel_affine_act_4core: LMEM overflow");
    }

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (t_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        for (uint32_t c0 = 0; c0 < cfg.C; c0 += tc_cap) {
            const uint32_t tc = std::min(tc_cap, cfg.C - c0);
            st.emit_dma_tensor(make_s2l_2d(1, tc, cfg.C, DmaFormat::Fp32,
                                           cfg.tag_params, cfg.offset_scale + static_cast<uint64_t>(c0) * 4ULL, a0));
            st.emit_dma_tensor(make_s2l_2d(1, tc, cfg.C, DmaFormat::Fp32,
                                           cfg.tag_params, cfg.offset_shift + static_cast<uint64_t>(c0) * 4ULL, b0));
            emit_lane_bcast(st, TiuPrec::Fp32, tc, a_bc, a0);
            emit_lane_bcast(st, TiuPrec::Fp32, tc, b_bc, b0);

            for (uint32_t lt = 0; lt < t_len[core]; lt += tm_cap) {
                const uint32_t tm = std::min(tm_cap, t_len[core] - lt);
                const uint32_t row0 = t_start[core] + lt;
                const uint64_t in_off = (static_cast<uint64_t>(row0) * in_stride + c0) * 2ULL;
                const uint64_t out_off = (static_cast<uint64_t>(row0) * out_stride + c0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tm, tc, in_stride, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + in_off, x_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tc, x_f, x_bf);
                emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tc, x_f, x_f, a_bc);
                emit_ar_bcast_c(st, ArEuType::Add, TiuPrec::Fp32, tm, tc, x_f, x_f, b_bc);
                if (cfg.act == TdnnActKind::Relu) {
                    emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tm, tc, x_f, x_f, f32_bits(0.0f));
                } else if (cfg.act == TdnnActKind::Sigmoid) {
                    emit_lmem_fp32_sigmoid(st, tm, tc, x_f, x_f, t0, t1, t2, t3);
                } else if (cfg.act == TdnnActKind::Silu) {
                    emit_lmem_fp32_sigmoid(st, tm, tc, x_f, t4, t0, t1, t2, t3);
                    emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tm, tc, x_f, x_f, t4);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tc, x_bf, x_f);
                st.emit_dma_tensor(make_l2s_2d(tm, tc, out_stride, DmaFormat::Bf16,
                                               x_bf, cfg.tag_out, cfg.offset_out + out_off));
            }
        }
    }
    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// 3. emit_segment_context_pool_4core
// ============================================================================

uint32_t emit_segment_context_pool_4core(MultiCoreCmdBuffer& cmd_buf, const SegmentContextPoolConfig& cfg) {
    if (cfg.T == 0 || cfg.C == 0 || (cfg.C % kNpuNum) != 0 || cfg.seg_len == 0) {
        throw std::invalid_argument("SegmentContextPoolConfig: invalid T, C, or seg_len");
    }
    const uint32_t in_stride = (cfg.in_row_stride > 0u) ? cfg.in_row_stride : cfg.C;
    if (in_stride < cfg.C) {
        throw std::invalid_argument("SegmentContextPoolConfig: in_row_stride < C");
    }
    const uint32_t S = div_up(cfg.T, cfg.seg_len);

    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t c_start[kCoreNum] = {0}, c_len[kCoreNum] = {0};
    partition_blocks_16(cfg.C, num_cores, c_start, c_len);
    const uint32_t max_c = *std::max_element(c_len, c_len + num_cores);
    if (max_c == 0) return 0;

    // Choose channel tile tc_cap (16 or 32) and whether all S segment means stay in LMEM FP32.
    uint32_t tc_cap = std::min<uint32_t>(max_c, 32u);
    const uint32_t tw_cap = std::min<uint32_t>(cfg.seg_len, 64u);
    auto calc_base = [&](uint32_t tc) -> uint32_t {
        uint32_t u = lmem_bytes(tw_cap, tc, TiuPrec::Bf16) +
                     lmem_bytes(tc, tw_cap, TiuPrec::Bf16) +
                     lmem_bytes(tc, tw_cap, TiuPrec::Fp32) +
                     4u * lmem_bytes(tc, 1, TiuPrec::Fp32) +
                     lmem_bytes(tc, 1, TiuPrec::Bf16) +
                     lmem_bytes(1, tc, TiuPrec::Bf16);
        return u;
    };
    const uint32_t per_seg_32 = lmem_bytes(tc_cap, 1, TiuPrec::Fp32);
    bool keep_segs_in_lmem = (calc_base(tc_cap) + static_cast<uint64_t>(S) * per_seg_32 <= kLaneSize);
    if (!keep_segs_in_lmem && tc_cap > 16u) {
        tc_cap = 16u;
        keep_segs_in_lmem = (calc_base(tc_cap) + static_cast<uint64_t>(S) * lmem_bytes(tc_cap, 1, TiuPrec::Fp32) <= kLaneSize);
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_bf     = alloc(lmem_bytes(tw_cap, tc_cap, TiuPrec::Bf16));
    const uint32_t b_bf     = alloc(lmem_bytes(tc_cap, tw_cap, TiuPrec::Bf16));
    const uint32_t x_f      = alloc(lmem_bytes(tc_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t g_sum_f  = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t s_sum_f  = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t tmp_f    = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t out_f    = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t out_bf   = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Bf16));
    const uint32_t row_bf   = alloc(lmem_bytes(1, tc_cap, TiuPrec::Bf16));
    const uint32_t seg_stride = lmem_bytes(tc_cap, 1, TiuPrec::Fp32);
    const uint32_t seg_base = keep_segs_in_lmem ? alloc(S * seg_stride) : 0u;
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_segment_context_pool_4core: LMEM overflow");
    }

    const float inv_T = 1.0f / static_cast<float>(cfg.T);

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (c_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);

        for (uint32_t lc = 0; lc < c_len[core]; lc += tc_cap) {
            const uint32_t tc = std::min(tc_cap, c_len[core] - lc);
            const uint32_t c0 = c_start[core] + lc;

            emit_ar_zero_f32(st, tc, 1, g_sum_f);

            for (uint32_t s = 0; s < S; ++s) {
                const uint32_t t_begin = s * cfg.seg_len;
                const uint32_t t_end = std::min(cfg.T, t_begin + cfg.seg_len);
                const uint32_t len_s = t_end - t_begin;

                emit_ar_zero_f32(st, tc, 1, s_sum_f);
                for (uint32_t t = t_begin; t < t_end; t += tw_cap) {
                    const uint32_t tw = std::min(tw_cap, t_end - t);
                    const uint64_t in_off = (static_cast<uint64_t>(t) * in_stride + c0) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tw, tc, in_stride, DmaFormat::Bf16,
                                                   cfg.tag_in, cfg.offset_in + in_off, a_bf));
                    emit_wc_ts_2d(st, TiuPrec::Bf16, tc, tw, b_bf, a_bf);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, tw, x_f, b_bf);
                    emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tc, tw, tmp_f, x_f);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1, s_sum_f, s_sum_f, tmp_f);
                }
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1, g_sum_f, g_sum_f, s_sum_f);
                const float inv_s = 1.0f / static_cast<float>(len_s);
                if (keep_segs_in_lmem) {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1,
                                  seg_base + s * seg_stride, s_sum_f, f32_bits(inv_s));
                } else {
                    emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1, out_f, s_sum_f, f32_bits(inv_s));
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, 1, out_bf, out_f);
                    emit_wc_ts_2d(st, TiuPrec::Bf16, 1, tc, row_bf, out_bf);
                    const uint64_t out_off = (static_cast<uint64_t>(s) * cfg.C + c0) * 2ULL;
                    st.emit_dma_tensor(make_l2s_2d(1, tc, cfg.C, DmaFormat::Bf16,
                                                   row_bf, cfg.tag_out, cfg.offset_out + out_off));
                }
            }

            // g_mean = g_sum / T
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1, g_sum_f, g_sum_f, f32_bits(inv_T));

            for (uint32_t s = 0; s < S; ++s) {
                const uint64_t out_off = (static_cast<uint64_t>(s) * cfg.C + c0) * 2ULL;
                if (keep_segs_in_lmem) {
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1,
                                out_f, seg_base + s * seg_stride, g_sum_f);
                } else {
                    st.emit_dma_tensor(make_s2l_2d(1, tc, cfg.C, DmaFormat::Bf16,
                                                   cfg.tag_out, cfg.offset_out + out_off, row_bf));
                    emit_wc_ts_2d(st, TiuPrec::Bf16, tc, 1, out_bf, row_bf);
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, 1, tmp_f, out_bf);
                    emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1, out_f, tmp_f, g_sum_f);
                }
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, 1, out_bf, out_f);
                emit_wc_ts_2d(st, TiuPrec::Bf16, 1, tc, row_bf, out_bf);
                st.emit_dma_tensor(make_l2s_2d(1, tc, cfg.C, DmaFormat::Bf16,
                                               row_bf, cfg.tag_out, cfg.offset_out + out_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// 4. emit_gated_mul_seg_write_4core
// ============================================================================

uint32_t emit_gated_mul_seg_write_4core(MultiCoreCmdBuffer& cmd_buf, const GatedMulSegWriteConfig& cfg) {
    if (cfg.T == 0 || cfg.C == 0 || cfg.seg_len == 0) {
        throw std::invalid_argument("GatedMulSegWriteConfig: invalid T, C, or seg_len");
    }
    const uint32_t y_stride = (cfg.y_row_stride > 0u) ? cfg.y_row_stride : cfg.C;
    const uint32_t dst_stride = (cfg.dst_row_stride > 0u) ? cfg.dst_row_stride : (cfg.dst_col_offset + cfg.C);
    if (y_stride < cfg.C || dst_stride < cfg.dst_col_offset + cfg.C) {
        throw std::invalid_argument("GatedMulSegWriteConfig: invalid row stride");
    }

    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t t_start[kCoreNum] = {0}, t_len[kCoreNum] = {0};
    partition_balanced(cfg.T, num_cores, t_start, t_len);
    const uint32_t max_t = *std::max_element(t_len, t_len + num_cores);
    if (max_t == 0) return 0;

    const uint32_t tc_cap = std::min<uint32_t>(cfg.C, 256u);
    const uint32_t tm_cap = std::min<uint32_t>(std::min(max_t, cfg.seg_len), 64u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t y_bf  = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Bf16));
    const uint32_t y_f   = alloc(lmem_bytes(tm_cap, tc_cap, TiuPrec::Fp32));
    const uint32_t m_bf  = alloc(lmem_bytes(1, tc_cap, TiuPrec::Bf16));
    const uint32_t m_f0  = alloc(lmem_bytes(1, tc_cap, TiuPrec::Fp32));
    const uint32_t m_bc  = alloc(lmem_bytes(kNpuNum, tc_cap, TiuPrec::Fp32));
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_gated_mul_seg_write_4core: LMEM overflow");
    }

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (t_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);
        const uint32_t core_end = t_start[core] + t_len[core];

        for (uint32_t c0 = 0; c0 < cfg.C; c0 += tc_cap) {
            const uint32_t tc = std::min(tc_cap, cfg.C - c0);
            uint32_t t = t_start[core];
            while (t < core_end) {
                const uint32_t s = t / cfg.seg_len;
                const uint32_t seg_end = std::min(core_end, (s + 1u) * cfg.seg_len);
                const uint64_t m_off = (static_cast<uint64_t>(s) * cfg.C + c0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(1, tc, cfg.C, DmaFormat::Bf16,
                                               cfg.tag_m_seg, cfg.offset_m_seg + m_off, m_bf));
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, 1, tc, m_f0, m_bf);
                emit_lane_bcast(st, TiuPrec::Fp32, tc, m_bc, m_f0);

                while (t < seg_end) {
                    const uint32_t tm = std::min(tm_cap, seg_end - t);
                    const uint64_t y_off = (static_cast<uint64_t>(t) * y_stride + c0) * 2ULL;
                    const uint64_t dst_off = (static_cast<uint64_t>(t) * dst_stride + cfg.dst_col_offset + c0) * 2ULL;
                    st.emit_dma_tensor(make_s2l_2d(tm, tc, y_stride, DmaFormat::Bf16,
                                                   cfg.tag_y, cfg.offset_y + y_off, y_bf));
                    emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tm, tc, y_f, y_bf);
                    emit_ar_bcast_c(st, ArEuType::Mul, TiuPrec::Fp32, tm, tc, y_f, y_f, m_bc);
                    emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tm, tc, y_bf, y_f);
                    st.emit_dma_tensor(make_l2s_2d(tm, tc, dst_stride, DmaFormat::Bf16,
                                                   y_bf, cfg.tag_dst, cfg.offset_dst + dst_off));
                    t += tm;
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
// 5. emit_stats_pool_4core
// ============================================================================

uint32_t emit_stats_pool_4core(MultiCoreCmdBuffer& cmd_buf, const StatsPoolConfig& cfg) {
    if (cfg.T == 0 || cfg.C == 0 || (cfg.C % kNpuNum) != 0) {
        throw std::invalid_argument("StatsPoolConfig: invalid T or C");
    }
    const uint32_t in_stride = (cfg.in_row_stride > 0u) ? cfg.in_row_stride : cfg.C;
    if (in_stride < cfg.C) {
        throw std::invalid_argument("StatsPoolConfig: in_row_stride < C");
    }

    const uint32_t num_cores = cmd_buf.num_cores();
    uint32_t c_start[kCoreNum] = {0}, c_len[kCoreNum] = {0};
    partition_blocks_16(cfg.C, num_cores, c_start, c_len);
    const uint32_t max_c = *std::max_element(c_len, c_len + num_cores);
    if (max_c == 0) return 0;

    const uint32_t tc_cap = std::min<uint32_t>(max_c, 32u);
    const uint32_t tw_cap = std::min<uint32_t>(cfg.T, 64u);

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t a_bf     = alloc(lmem_bytes(tw_cap, tc_cap, TiuPrec::Bf16));
    const uint32_t b_bf     = alloc(lmem_bytes(tc_cap, tw_cap, TiuPrec::Bf16));
    const uint32_t x_f      = alloc(lmem_bytes(tc_cap, tw_cap, TiuPrec::Fp32));
    const uint32_t sum_x    = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t sum_x2   = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t tmp_f    = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t var_f    = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Fp32));
    const uint32_t out_bf   = alloc(lmem_bytes(tc_cap, 1, TiuPrec::Bf16));
    const uint32_t row_bf   = alloc(lmem_bytes(1, tc_cap, TiuPrec::Bf16));
    if (cur > kLaneSize) {
        throw std::runtime_error("emit_stats_pool_4core: LMEM overflow");
    }

    const float inv_T = 1.0f / static_cast<float>(cfg.T);
    const float var_scale = (cfg.unbiased && cfg.T > 1u)
                                ? (static_cast<float>(cfg.T) / static_cast<float>(cfg.T - 1u))
                                : 1.0f;

    for (uint32_t core = 0; core < num_cores; ++core) {
        if (c_len[core] == 0) continue;
        auto& st = cmd_buf.core(core);

        for (uint32_t lc = 0; lc < c_len[core]; lc += tc_cap) {
            const uint32_t tc = std::min(tc_cap, c_len[core] - lc);
            const uint32_t c0 = c_start[core] + lc;

            emit_ar_zero_f32(st, tc, 1, sum_x);
            emit_ar_zero_f32(st, tc, 1, sum_x2);

            for (uint32_t t = 0; t < cfg.T; t += tw_cap) {
                const uint32_t tw = std::min(tw_cap, cfg.T - t);
                const uint64_t in_off = (static_cast<uint64_t>(t) * in_stride + c0) * 2ULL;
                st.emit_dma_tensor(make_s2l_2d(tw, tc, in_stride, DmaFormat::Bf16,
                                               cfg.tag_in, cfg.offset_in + in_off, a_bf));
                emit_wc_ts_2d(st, TiuPrec::Bf16, tc, tw, b_bf, a_bf);
                emit_ar_cast(st, TiuPrec::Fp32, TiuPrec::Bf16, tc, tw, x_f, b_bf);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, tc, tw, tmp_f, x_f);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1, sum_x, sum_x, tmp_f);
                emit_reduce_w(st, ReduceEuType::PowerSum, TiuPrec::Fp32, tc, tw, tmp_f, x_f);
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, tc, 1, sum_x2, sum_x2, tmp_f);
            }

            // mean = sum_x / T; m2 = sum_x2 / T
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1, sum_x, sum_x, f32_bits(inv_T));
            emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1, sum_x2, sum_x2, f32_bits(inv_T));

            // Write mean to out[0..C)
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, 1, out_bf, sum_x);
            emit_wc_ts_2d(st, TiuPrec::Bf16, 1, tc, row_bf, out_bf);
            st.emit_dma_tensor(make_l2s_2d(1, tc, 2u * cfg.C, DmaFormat::Bf16,
                                           row_bf, cfg.tag_out, cfg.offset_out + static_cast<uint64_t>(c0) * 2ULL));

            // var = max(0, (m2 - mean^2) * var_scale); sd = var * rsqrt(max(var, 1e-12))
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1, tmp_f, sum_x, sum_x);
            emit_ar_bin(st, ArEuType::Sub, TiuPrec::Fp32, tc, 1, var_f, sum_x2, tmp_f);
            if (var_scale != 1.0f) {
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1, var_f, var_f, f32_bits(var_scale));
            }
            emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tc, 1, var_f, var_f, f32_bits(0.0f));
            emit_ar_const(st, ArEuType::Max, TiuPrec::Fp32, tc, 1, tmp_f, var_f, f32_bits(1e-12f));
            emit_rsqrt_fp32(st, tc, 1, tmp_f, tmp_f);
            emit_ar_bin(st, ArEuType::Mul, TiuPrec::Fp32, tc, 1, var_f, var_f, tmp_f);

            // Write sd to out[C..2*C)
            emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, tc, 1, out_bf, var_f);
            emit_wc_ts_2d(st, TiuPrec::Bf16, 1, tc, row_bf, out_bf);
            st.emit_dma_tensor(make_l2s_2d(1, tc, 2u * cfg.C, DmaFormat::Bf16,
                                           row_bf, cfg.tag_out,
                                           cfg.offset_out + static_cast<uint64_t>(cfg.C + c0) * 2ULL));
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return cur;
}

// ============================================================================
// Pure FP32 CPU Reference Helpers
// ============================================================================

std::vector<float> cpu_ref_permute_nchw_to_nwch(const float* src, uint32_t N, uint32_t C, uint32_t H, uint32_t W) {
    std::vector<float> out(static_cast<size_t>(N) * W * C * H, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t c = 0; c < C; ++c) {
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t w = 0; w < W; ++w) {
                    const size_t si = ((static_cast<size_t>(n) * C + c) * H + h) * W + w;
                    const size_t di = ((static_cast<size_t>(n) * W + w) * C + c) * H + h;
                    out[di] = src[si];
                }
            }
        }
    }
    return out;
}

std::vector<float> cpu_ref_channel_affine_act(const float* src, uint32_t T, uint32_t C,
                                              const float* scale, const float* shift, TdnnActKind act) {
    std::vector<float> out(static_cast<size_t>(T) * C, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t c = 0; c < C; ++c) {
            float v = src[static_cast<size_t>(t) * C + c] * scale[c] + shift[c];
            if (act == TdnnActKind::Relu) v = std::max(0.0f, v);
            else if (act == TdnnActKind::Sigmoid) v = 1.0f / (1.0f + std::exp(-v));
            else if (act == TdnnActKind::Silu) v = v / (1.0f + std::exp(-v));
            out[static_cast<size_t>(t) * C + c] = v;
        }
    }
    return out;
}

std::vector<float> cpu_ref_segment_context_pool(const float* src, uint32_t T, uint32_t C, uint32_t seg_len) {
    const uint32_t S = div_up(T, seg_len);
    std::vector<double> gsum(C, 0.0);
    std::vector<double> ssum(static_cast<size_t>(S) * C, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t s = t / seg_len;
        for (uint32_t c = 0; c < C; ++c) {
            const double v = static_cast<double>(src[static_cast<size_t>(t) * C + c]);
            gsum[c] += v;
            ssum[static_cast<size_t>(s) * C + c] += v;
        }
    }
    std::vector<float> out(static_cast<size_t>(S) * C, 0.0f);
    for (uint32_t s = 0; s < S; ++s) {
        const uint32_t t0 = s * seg_len;
        const uint32_t len_s = std::min(seg_len, T - t0);
        for (uint32_t c = 0; c < C; ++c) {
            const double sm = ssum[static_cast<size_t>(s) * C + c] / static_cast<double>(len_s);
            const double gm = gsum[c] / static_cast<double>(T);
            out[static_cast<size_t>(s) * C + c] = static_cast<float>(sm + gm);
        }
    }
    return out;
}

std::vector<float> cpu_ref_gated_mul_seg_write(const float* y, const float* m_seg,
                                               uint32_t T, uint32_t C, uint32_t seg_len) {
    std::vector<float> out(static_cast<size_t>(T) * C, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t s = t / seg_len;
        for (uint32_t c = 0; c < C; ++c) {
            out[static_cast<size_t>(t) * C + c] =
                y[static_cast<size_t>(t) * C + c] * m_seg[static_cast<size_t>(s) * C + c];
        }
    }
    return out;
}

std::vector<float> cpu_ref_stats_pool(const float* src, uint32_t T, uint32_t C, bool unbiased) {
    std::vector<float> out(static_cast<size_t>(2u) * C, 0.0f);
    const double var_scale = (unbiased && T > 1u)
                                 ? (static_cast<double>(T) / static_cast<double>(T - 1u))
                                 : 1.0;
    for (uint32_t c = 0; c < C; ++c) {
        double s1 = 0.0, s2 = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            const double v = static_cast<double>(src[static_cast<size_t>(t) * C + c]);
            s1 += v;
            s2 += v * v;
        }
        const double mean = s1 / static_cast<double>(T);
        const double m2 = s2 / static_cast<double>(T);
        const double var = std::max(0.0, (m2 - mean * mean) * var_scale);
        out[c] = static_cast<float>(mean);
        out[C + c] = static_cast<float>(std::sqrt(var));
    }
    return out;
}

} // namespace cv84x6
