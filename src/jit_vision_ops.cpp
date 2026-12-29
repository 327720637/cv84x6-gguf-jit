#include "cv84x6/jit_vision_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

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
    return align_up(w, kEuBytes / eb);
}

inline uint32_t eu_align_dma_elems(uint32_t w, DmaFormat f) {
    const uint32_t eb = dma_elem_bytes(f);
    return align_up(w, kEuBytes / eb);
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
                 TiuPrec res_prec = TiuPrec::Fp32) {
    Mm2Desc m;
    m.tsk_eu_typ = eu_type;
    m.opt_opd0_prec = TiuPrec::Bf16;
    m.opt_opd1_prec = TiuPrec::Bf16;
    m.opt_res0_prec = res_prec;
    m.opt_opd2_const = 1;
    m.opt_res_add = 0u;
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

void split_heads_across_cores(uint32_t total_heads, uint32_t num_cores,
                              uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    for (uint32_t c = 0; c < kCoreNum; ++c) {
        out_start[c] = 0;
        out_len[c] = 0;
    }
    const uint32_t base = total_heads / num_cores;
    const uint32_t rem = total_heads % num_cores;
    uint32_t cur = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t len = base + (c < rem ? 1u : 0u);
        out_start[c] = cur;
        out_len[c] = len;
        cur += len;
    }
}

uint32_t window_attn_lmem_bytes(uint32_t bw, uint32_t head_dim) {
    uint32_t cur = 0;
    auto add = [&](uint32_t sz) { cur += align64(sz); };
    add(lmem_tensor_bytes(bw, bw, TiuPrec::Fp32));      // wmask_full
    add(lmem_tensor_bytes(bw, bw, TiuPrec::Fp32));      // wmask_tail
    add(lmem_tensor_bytes(bw, head_dim, TiuPrec::Bf16));// q_bf
    add(lmem_tensor_bytes(bw, head_dim, TiuPrec::Bf16));// k_bf
    add(lmem_tensor_bytes(bw, head_dim, TiuPrec::Bf16));// v_bf
    add(lmem_tensor_bytes(bw, bw, TiuPrec::Fp32));      // s_f32
    add(lmem_tensor_bytes(bw, bw, TiuPrec::Fp32));      // p_f32
    add(lmem_tensor_bytes(bw, bw, TiuPrec::Bf16));      // s_bf
    add(3u * lmem_tensor_bytes(bw, bw, TiuPrec::Fp32)); // exp_t[3]
    add(lmem_tensor_bytes(bw, head_dim, TiuPrec::Fp32));// o_f32
    add(lmem_tensor_bytes(bw, head_dim, TiuPrec::Bf16));// o_bf
    add(3u * lmem_tensor_bytes(bw, 1, TiuPrec::Fp32));  // row_max, row_sum, row_rcp
    return cur;
}

} // namespace

uint32_t plan_vision_window_attention_tile(uint32_t S, uint32_t window_size, uint32_t head_dim) {
    if (S == 0 || window_size == 0 || window_size > 64u || (S % window_size) != 0 ||
        head_dim == 0 || (head_dim % 8u) != 0) {
        return 0u;
    }
    const uint32_t max_wins = std::min(S / window_size, 64u / window_size);
    uint32_t wins = std::max(1u, max_wins);
    while (wins > 1u && window_attn_lmem_bytes(wins * window_size, head_dim) > kLaneSize) {
        --wins;
    }
    const uint32_t bw = wins * window_size;
    if (window_attn_lmem_bytes(bw, head_dim) > kLaneSize) return 0u;
    return bw;
}

void fill_vision_window_mask(uint32_t B_w, uint32_t window_size, float* out_mask) {
    for (uint32_t r = 0; r < B_w; ++r) {
        const uint32_t wr = r / window_size;
        float* row = out_mask + static_cast<size_t>(r) * B_w;
        for (uint32_t c = 0; c < B_w; ++c) {
            row[c] = (wr == (c / window_size)) ? 0.0f : -1e9f;
        }
    }
}

uint32_t emit_vision_window_attention_4core(MultiCoreCmdBuffer& cmd_buf,
                                            const VisionWindowAttentionConfig& cfg) {
    const uint32_t num_cores = cmd_buf.num_cores();
    if (cfg.S == 0 || cfg.window_size == 0 || cfg.window_size > 64u ||
        (cfg.S % cfg.window_size) != 0 || cfg.n_heads == 0 ||
        cfg.head_dim == 0 || (cfg.head_dim % 8u) != 0) {
        throw std::invalid_argument("VisionWindowAttentionConfig: invalid dimensions");
    }

    const uint32_t S = cfg.S;
    const uint32_t W = cfg.window_size;
    const uint32_t D = cfg.head_dim;
    const uint32_t H = cfg.n_heads * D;
    const float attn_scale = (cfg.attn_scale > 0.0f)
                                 ? cfg.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(D)));

    const uint32_t B_w = plan_vision_window_attention_tile(S, W, D);
    if (B_w == 0) {
        throw std::runtime_error("VisionWindowAttention: LMEM exceeded for window_size=" +
                                 std::to_string(W) + " head_dim=" + std::to_string(D));
    }

    uint32_t cur = 0;
    auto alloc = [&](uint32_t sz) { uint32_t a = cur; cur += align64(sz); return a; };
    const uint32_t wmask_full_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Fp32));
    const uint32_t wmask_tail_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Fp32));
    const uint32_t q_bf_addr = alloc(lmem_tensor_bytes(B_w, D, TiuPrec::Bf16));
    const uint32_t k_bf_addr = alloc(lmem_tensor_bytes(B_w, D, TiuPrec::Bf16));
    const uint32_t v_bf_addr = alloc(lmem_tensor_bytes(B_w, D, TiuPrec::Bf16));
    const uint32_t s_f32_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Fp32));
    const uint32_t p_f32_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Fp32));
    const uint32_t s_bf_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Bf16));
    const uint32_t exp_t0_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Fp32));
    const uint32_t exp_t1_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Fp32));
    const uint32_t exp_t2_addr = alloc(lmem_tensor_bytes(B_w, B_w, TiuPrec::Fp32));
    const uint32_t o_f32_addr = alloc(lmem_tensor_bytes(B_w, D, TiuPrec::Fp32));
    const uint32_t o_bf_addr = alloc(lmem_tensor_bytes(B_w, D, TiuPrec::Bf16));
    const uint32_t row_max_addr = alloc(lmem_tensor_bytes(B_w, 1, TiuPrec::Fp32));
    const uint32_t row_sum_addr = alloc(lmem_tensor_bytes(B_w, 1, TiuPrec::Fp32));
    const uint32_t row_rcp_addr = alloc(lmem_tensor_bytes(B_w, 1, TiuPrec::Fp32));

    const uint32_t peak_lmem = cur;
    if (peak_lmem > kLaneSize) {
        throw std::runtime_error("VisionWindowAttention LMEM exceeds 256 KiB/lane");
    }

    const uint32_t tail_bw = S % B_w;
    uint32_t core_h_start[kCoreNum]{};
    uint32_t core_h_len[kCoreNum]{};
    split_heads_across_cores(cfg.n_heads, num_cores, core_h_start, core_h_len);

    for (uint32_t c = 0; c < num_cores; ++c) {
        if (core_h_len[c] == 0) continue;
        auto& st = cmd_buf.core(c);

        // Preload static block-diagonal window masks once per core (full tile and optional tail tile).
        if (S >= B_w) {
            st.emit_dma_tensor(make_s2l_2d(B_w, B_w, B_w, DmaFormat::Fp32,
                                           cfg.tag_mask, cfg.offset_window_mask, wmask_full_addr));
        }
        if (tail_bw > 0u) {
            st.emit_dma_tensor(make_s2l_2d(tail_bw, tail_bw, B_w, DmaFormat::Fp32,
                                           cfg.tag_mask, cfg.offset_window_mask, wmask_tail_addr));
        }

        for (uint32_t lh = 0; lh < core_h_len[c]; ++lh) {
            const uint32_t h = core_h_start[c] + lh;
            for (uint32_t q_off = 0; q_off < S; q_off += B_w) {
                const uint32_t cur_bw = std::min(B_w, S - q_off);
                const uint32_t mask_addr = (cur_bw == B_w) ? wmask_full_addr : wmask_tail_addr;
                const uint64_t row_off = (static_cast<uint64_t>(q_off) * H + static_cast<uint64_t>(h) * D) * 2ULL;

                st.emit_dma_tensor(make_s2l_2d(cur_bw, D, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_q + row_off, q_bf_addr));
                st.emit_dma_tensor(make_s2l_2d(cur_bw, D, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_k + row_off, k_bf_addr));
                st.emit_dma_tensor(make_s2l_2d(cur_bw, D, H, DmaFormat::Bf16,
                                               cfg.tag_act, cfg.offset_v + row_off, v_bf_addr));

                // S = (Q @ K^T) * attn_scale + block_diagonal_window_mask
                st.emit_mm2(make_mm2(Mm2EuType::NT, cur_bw, cur_bw, cur_bw, D,
                                     q_bf_addr, k_bf_addr, s_f32_addr, TiuPrec::Fp32));
                emit_ar_const(st, ArEuType::Mul, TiuPrec::Fp32, cur_bw, cur_bw,
                              s_f32_addr, s_f32_addr, f32_bits(attn_scale));
                emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_bw, cur_bw,
                            s_f32_addr, s_f32_addr, mask_addr);

                // Exact single-pass FP32 softmax over each window tile
                emit_reduce_w(st, ReduceEuType::Max, TiuPrec::Fp32, cur_bw, cur_bw, row_max_addr, s_f32_addr);
                emit_ar_bcast_w(st, ArEuType::Sub, TiuPrec::Fp32, cur_bw, cur_bw,
                                s_f32_addr, s_f32_addr, row_max_addr);
                emit_lmem_fp32_exp(st, cur_bw, cur_bw, s_f32_addr, p_f32_addr,
                                   exp_t0_addr, exp_t1_addr, exp_t2_addr);
                emit_reduce_w(st, ReduceEuType::Sum, TiuPrec::Fp32, cur_bw, cur_bw, row_sum_addr, p_f32_addr);
                emit_rcp_pos_fp32(st, cur_bw, 1, row_rcp_addr, row_sum_addr);
                emit_ar_bcast_w(st, ArEuType::Mul, TiuPrec::Fp32, cur_bw, cur_bw,
                                p_f32_addr, p_f32_addr, row_rcp_addr);

                // O = bf16(P) @ V
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bw, cur_bw, s_bf_addr, p_f32_addr);
                st.emit_mm2(make_mm2(Mm2EuType::NN, cur_bw, D, cur_bw, D,
                                     s_bf_addr, v_bf_addr, o_f32_addr, TiuPrec::Fp32));
                emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, cur_bw, D, o_bf_addr, o_f32_addr);
                st.emit_dma_tensor(make_l2s_2d(cur_bw, D, H, DmaFormat::Bf16,
                                               o_bf_addr, cfg.tag_act, cfg.offset_out + row_off));
            }
        }
    }

    if (cfg.emit_end_barrier) {
        cmd_buf.emit_all_cores_barrier(cfg.barrier_msg_id);
    }
    return peak_lmem;
}

} // namespace cv84x6
