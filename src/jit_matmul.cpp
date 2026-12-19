#include "cv84x6/jit_matmul.hpp"

#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>

namespace cv84x6 {

namespace {

inline uint32_t align64(uint32_t x) {
    return align_up(x, 64u);
}

inline uint32_t bf16_eu_stride(uint32_t w) {
    return align_up(w, kEuBytes / 2u); // EU_NUM(BF16) = 16
}

inline uint32_t u8_eu_stride(uint32_t w_bytes) {
    return align_up(w_bytes, kEuBytes); // EU_NUM(U8) = 32
}

struct LmemPlan {
    uint32_t x_addr[2] = {0, 0};       // Ping-pong X when K-tiling (single x_addr[0] when tk==K)
    uint32_t y_out_addr[2] = {0, 0};   // Ping-pong output Y
    uint32_t y_t_addr = 0;             // M==1 transpose scratch [1, tn, 1, 1] BF16
    uint32_t y_part_addr = 0;          // Partial K-tile scratch (only used when tk < K)
    uint32_t w_addr[2] = {0, 0};       // Ping-pong raw W4/W8
    uint32_t q_addr[2] = {0, 0};       // Ping-pong scale_zp (or single preloaded q_addr[0])
    uint32_t dq_addr = 0;              // Dequantized BF16 weight [1, tn, 1, tk]
    uint32_t total_bytes = 0;
};

LmemPlan layout_lmem(uint32_t tm, uint32_t tk, uint32_t tn,
                     uint32_t max_core_n, uint32_t K,
                     uint32_t group_size, uint32_t weight_bits,
                     bool decode_path, bool preload_all_q) {
    LmemPlan p;
    uint32_t cursor = 0;

    const bool multi_k = (tk < K);
    const uint32_t tk_bytes = (weight_bits == 4) ? (tk / 2) : tk;
    const uint32_t ng_tile = tk / group_size;
    const uint32_t ng_total = K / group_size;

    const uint32_t x_lanes = div_up(tm, kNpuNum);
    const uint32_t x_one = align64(x_lanes * bf16_eu_stride(tk) * 2u);
    p.x_addr[0] = cursor;
    cursor += x_one;
    if (multi_k) {
        p.x_addr[1] = cursor;
        cursor += x_one;
    } else {
        p.x_addr[1] = p.x_addr[0];
    }

    const uint32_t w_lanes = div_up(tn, kNpuNum);
    const uint32_t w_one = align64(w_lanes * u8_eu_stride(tk_bytes));
    p.w_addr[0] = cursor;
    cursor += w_one;
    p.w_addr[1] = cursor;
    cursor += w_one;

    if (preload_all_q) {
        const uint32_t q_all_lanes = div_up(max_core_n, kNpuNum);
        const uint32_t q_all_bytes = align64(q_all_lanes * ng_total * 4u);
        p.q_addr[0] = cursor;
        p.q_addr[1] = cursor;
        cursor += q_all_bytes;
    } else {
        const uint32_t q_one = align64(w_lanes * ng_tile * 4u);
        p.q_addr[0] = cursor;
        cursor += q_one;
        p.q_addr[1] = cursor;
        cursor += q_one;
    }

    const uint32_t dq_bytes = align64(w_lanes * bf16_eu_stride(tk) * 2u);
    p.dq_addr = cursor;
    cursor += dq_bytes;

    if (decode_path) {
        // Y_T: [1, tn, 1, 1] BF16 -> w_lanes * EU_BYTES
        const uint32_t yt_one = align64(w_lanes * kEuBytes);
        p.y_t_addr = cursor;
        cursor += yt_one;
        if (multi_k) {
            p.y_part_addr = cursor;
            cursor += yt_one;
        }
        // Y_out: [1, 1, 1, tn] BF16 -> 1 lane * align_up(tn, 16) * 2
        const uint32_t y_one = align64(bf16_eu_stride(tn) * 2u);
        p.y_out_addr[0] = cursor;
        cursor += y_one;
        p.y_out_addr[1] = cursor;
        cursor += y_one;
    } else {
        // Y_out: [1, tm, 1, tn] BF16
        const uint32_t y_one = align64(x_lanes * bf16_eu_stride(tn) * 2u);
        p.y_out_addr[0] = cursor;
        cursor += y_one;
        p.y_out_addr[1] = cursor;
        cursor += y_one;
        if (multi_k) {
            p.y_part_addr = cursor;
            cursor += y_one;
        }
    }

    p.total_bytes = cursor;
    return p;
}

void validate_config(const Dq2MatMulConfig& cfg) {
    if (cfg.M == 0 || cfg.K == 0 || cfg.N == 0) {
        throw std::invalid_argument("Dq2MatMulConfig M, K, N must be > 0");
    }
    if (cfg.weight_bits != 4 && cfg.weight_bits != 8) {
        throw std::invalid_argument("Dq2MatMulConfig weight_bits must be 4 or 8");
    }
    if (cfg.group_size != 32 && cfg.group_size != 64 &&
        cfg.group_size != 128 && cfg.group_size != 256) {
        throw std::invalid_argument("Dq2MatMulConfig group_size must be 32/64/128/256");
    }
    if (cfg.K % cfg.group_size != 0) {
        throw std::invalid_argument("Dq2MatMulConfig K must be a multiple of group_size");
    }
}

void partition_n_4core(uint32_t N, uint32_t out_start[kCoreNum], uint32_t out_len[kCoreNum]) {
    uint32_t pos = 0;
    if (N >= kCoreNum * kNpuNum && (N % kNpuNum) == 0) {
        // Keep each core's N slice a multiple of 16 (NPU_NUM) for 100% lane efficiency
        uint32_t blocks = N / kNpuNum;
        uint32_t base = blocks / kCoreNum;
        uint32_t rem = blocks % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            uint32_t len = (base + (c < rem ? 1u : 0u)) * kNpuNum;
            out_start[c] = pos;
            out_len[c] = len;
            pos += len;
        }
    } else {
        uint32_t base = N / kCoreNum;
        uint32_t rem = N % kCoreNum;
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            uint32_t len = base + (c < rem ? 1u : 0u);
            out_start[c] = pos;
            out_len[c] = len;
            pos += len;
        }
    }
    assert(pos == N);
}

DmaTensorDesc make_s2l_x(uint32_t tm, uint32_t tk, uint32_t K,
                         uint8_t tag_x, uint64_t off_x,
                         uint32_t m_off, uint32_t k_off,
                         uint32_t dst_lmem) {
    uint32_t tk_eu = bf16_eu_stride(tk);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Bf16;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tm);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(tk);
    d.src_nstride = tm * K;
    d.src_cstride = K;
    d.src_hstride = K;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tm);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(tk);
    d.dst_nstride = div_up(tm, kNpuNum) * tk_eu;
    d.dst_cstride = tk_eu;
    d.dst_hstride = tk_eu;
    d.dst_wstride = 1;

    uint64_t byte_off = (static_cast<uint64_t>(m_off) * K + k_off) * 2ULL;
    d.src_addr = make_tagged_addr(tag_x, off_x + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_weight(uint32_t tn, uint32_t tk_bytes, uint32_t K_bytes,
                              uint8_t tag_w, uint64_t off_w,
                              uint32_t n_off, uint32_t k_byte_off,
                              uint32_t dst_lmem) {
    uint32_t tk_eu = u8_eu_stride(tk_bytes);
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

    uint64_t byte_off = static_cast<uint64_t>(n_off) * K_bytes + k_byte_off;
    d.src_addr = make_tagged_addr(tag_w, off_w + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_s2l_scale_zp(uint32_t tn, uint32_t ng_tile, uint32_t ng_total,
                                uint8_t tag_q, uint64_t off_q,
                                uint32_t n_off, uint32_t grp_off,
                                uint32_t dst_lmem) {
    // dq2 opd1 uses Layout.compact (NO EU padding on w!)
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Int32;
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

    uint64_t byte_off = (static_cast<uint64_t>(n_off) * ng_total + grp_off) * 4ULL;
    d.src_addr = make_tagged_addr(tag_q, off_q + byte_off);
    d.dst_addr = make_lmem_dma_addr(dst_lmem);
    return d;
}

DmaTensorDesc make_l2s_y(uint32_t tm, uint32_t tn, uint32_t N,
                         uint32_t src_lmem,
                         uint8_t tag_y, uint64_t off_y,
                         uint32_t m_off, uint32_t n_off) {
    uint32_t tn_eu = bf16_eu_stride(tn);
    DmaTensorDesc d;
    d.stride_enable = 1;
    d.src_data_format = DmaFormat::Bf16;
    d.src_nsize = 1;
    d.src_csize = static_cast<uint16_t>(tm);
    d.src_hsize = 1;
    d.src_wsize = static_cast<uint16_t>(tn);
    d.src_nstride = div_up(tm, kNpuNum) * tn_eu;
    d.src_cstride = tn_eu;
    d.src_hstride = tn_eu;
    d.src_wstride = 1;

    d.dst_nsize = 1;
    d.dst_csize = static_cast<uint16_t>(tm);
    d.dst_hsize = 1;
    d.dst_wsize = static_cast<uint16_t>(tn);
    d.dst_nstride = 1;
    d.dst_cstride = N;
    d.dst_hstride = 1;
    d.dst_wstride = 1;

    uint64_t byte_off = (static_cast<uint64_t>(m_off) * N + n_off) * 2ULL;
    d.src_addr = make_lmem_dma_addr(src_lmem);
    d.dst_addr = make_tagged_addr(tag_y, off_y + byte_off);
    return d;
}

RqDqDesc make_dq2_op(uint32_t tn, uint32_t tk, uint32_t group_size,
                     uint32_t weight_bits, bool weight_signed,
                     uint32_t w_lmem, uint32_t q_lmem, uint32_t dq_lmem) {
    RqDqDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 4;
    d.tsk_eu_typ = RqDqEuType::Dq2;
    d.opt_opd0_prec = (weight_bits == 4) ? TiuPrec::Int4 : TiuPrec::Int8;
    d.opt_opd0_sign = weight_signed ? 1 : 0;
    d.opt_res0_prec = TiuPrec::Bf16;
    d.opt_res0_sign = 1;
    d.opd2_n_str = RqDqDesc::encode_dq2_gsize(group_size);
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(tn);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(tk);
    d.opd0_addr = w_lmem;
    d.opd1_addr = q_lmem;
    d.res0_addr = dq_lmem;
    return d;
}

Mm2Desc make_mm2_nt(uint32_t left_rows, uint32_t inner_k, uint32_t right_rows,
                    uint32_t left_lmem, uint32_t right_lmem, uint32_t out_lmem,
                    bool accumulate) {
    Mm2Desc d;
    d.cmd_short = 1;
    d.tsk_typ = 2;
    d.tsk_eu_typ = Mm2EuType::NT;
    d.opt_opd0_prec = TiuPrec::Bf16;
    d.opt_opd1_prec = TiuPrec::Bf16;
    d.opt_res0_prec = TiuPrec::Bf16;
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

CwBcDesc make_wc_ts_1d(uint32_t tn, uint32_t src_lmem, uint32_t dst_lmem) {
    CwBcDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 5;
    d.tsk_eu_typ = CwBcEuType::WcTs;
    d.opt_res0_prec = TiuPrec::Bf16;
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

ArDesc make_bf16_add_2d(uint32_t rows, uint32_t cols,
                        uint32_t dst_lmem, uint32_t src0_lmem, uint32_t src1_lmem) {
    ArDesc d;
    d.cmd_short = 1;
    d.tsk_typ = 3;
    d.tsk_eu_typ = ArEuType::Add;
    d.tsk_opd_num = 2;
    d.opt_res0_prec = TiuPrec::Bf16;
    d.opt_opd0_prec = TiuPrec::Bf16;
    d.opt_opd1_prec = TiuPrec::Bf16;
    d.opt_res0_sign = 1;
    d.opt_opd0_sign = 1;
    d.opt_opd1_sign = 1;
    d.short_res0_str = ShortStride::AlignEu;
    d.short_opd0_str = ShortStride::AlignEu;
    d.short_opd1_str = ShortStride::AlignEu;
    d.res0_n = 1;
    d.res0_c = static_cast<uint16_t>(rows);
    d.res0_h = 1;
    d.res0_w = static_cast<uint16_t>(cols);
    d.res0_addr = dst_lmem;
    d.opd0_addr = src0_lmem;
    d.opd1_addr = src1_lmem;
    return d;
}

} // namespace

Dq2MatMulTilingInfo plan_dq2_matmul_tiling(const Dq2MatMulConfig& cfg) {
    validate_config(cfg);

    Dq2MatMulTilingInfo info;
    partition_n_4core(cfg.N, info.core_n_start, info.core_n_len);
    uint32_t max_core_n = *std::max_element(info.core_n_len, info.core_n_len + kCoreNum);
    info.use_decode_transpose_path = (cfg.M == 1);

    // Choose Tm (1 for decode; up to 64 for prefill)
    uint32_t tm = (cfg.force_tm > 0) ? std::min(cfg.force_tm, cfg.M)
                                     : (cfg.M == 1 ? 1u : std::min<uint32_t>(cfg.M, 64u));

    // Candidate Tk values: prefer full K (single K-tile, zero K-reduction overhead!)
    std::vector<uint32_t> tk_candidates;
    if (cfg.force_tk > 0) {
        if (cfg.force_tk % cfg.group_size != 0) {
            throw std::invalid_argument("force_tk must be a multiple of group_size");
        }
        tk_candidates.push_back(std::min(cfg.force_tk, cfg.K));
    } else {
        tk_candidates.push_back(cfg.K);
        for (uint32_t cand : {4096u, 3072u, 2048u, 1024u, 512u, 256u}) {
            if (cand < cfg.K && (cand % cfg.group_size) == 0) {
                tk_candidates.push_back(cand);
            }
        }
        if (tk_candidates.back() > cfg.group_size) {
            tk_candidates.push_back(cfg.group_size);
        }
    }

    // Candidate Tn values: balance large contiguous DDR bursts with low pipeline fill/drain bubbles.
    // Prefer Tn in [64..192] (multiples of 16) that divide max_core_n cleanly when possible.
    std::vector<uint32_t> tn_candidates;
    if (cfg.force_tn > 0) {
        tn_candidates.push_back(std::min(cfg.force_tn, max_core_n));
    } else {
        uint32_t tn_cap = (cfg.M == 1) ? 192u : 128u;
        // First try clean divisors of max_core_n in [64..tn_cap] (multiples of 16)
        // preferring ~6..16 tiles per core so startup/drain bubble is small while DMA bursts stay >= 128 KiB.
        uint32_t target_tiles = (max_core_n >= 1024) ? 8u : 4u;
        uint32_t ideal_tn = align_up(div_up(max_core_n, target_tiles), kNpuNum);
        ideal_tn = std::max<uint32_t>(kNpuNum, std::min(ideal_tn, tn_cap));

        // Build ordered preference list of Tn candidates
        for (uint32_t t = std::min(tn_cap, align_up(max_core_n, kNpuNum)); t >= kNpuNum; t -= kNpuNum) {
            uint32_t eff_t = std::min(t, max_core_n);
            if (eff_t <= ideal_tn && (max_core_n % eff_t) == 0) {
                tn_candidates.push_back(eff_t);
            }
        }
        for (uint32_t t = std::min(tn_cap, align_up(max_core_n, kNpuNum)); t >= kNpuNum; t -= kNpuNum) {
            uint32_t eff_t = std::min(t, max_core_n);
            if (std::find(tn_candidates.begin(), tn_candidates.end(), eff_t) == tn_candidates.end()) {
                tn_candidates.push_back(eff_t);
            }
        }
        if (tn_candidates.empty()) {
            tn_candidates.push_back(std::max<uint32_t>(1u, max_core_n));
        }
    }

    // Search for the best fitting (tm, tk, tn, preload_all_q) within kLaneSize (256 KiB)
    for (uint32_t cur_tm = tm; cur_tm >= 1; ) {
        for (uint32_t tk : tk_candidates) {
            for (uint32_t tn : tn_candidates) {
                // Only allow preload_all_q when single K-tile, single M-tile, and Q fits <= 48 KiB/lane
                // AND max_core_n is a multiple of 16 (or single tile) so tile offsets align to lane 0!
                const bool can_preload_q =
                    (tk == cfg.K) && (cur_tm == cfg.M) &&
                    ((tn % kNpuNum) == 0 || tn >= max_core_n) &&
                    (div_up(max_core_n, kNpuNum) * (cfg.K / cfg.group_size) * 4u <= 48u * 1024u);

                for (bool preload_q : {can_preload_q, false}) {
                    if (preload_q && !can_preload_q) continue;
                    LmemPlan plan = layout_lmem(cur_tm, tk, tn, max_core_n, cfg.K,
                                                cfg.group_size, cfg.weight_bits,
                                                info.use_decode_transpose_path, preload_q);
                    if (plan.total_bytes <= kLaneSize) {
                        info.tm = cur_tm;
                        info.tk = tk;
                        info.tn = tn;
                        info.preload_all_scale_zp = preload_q;
                        info.peak_lmem_bytes_per_lane = plan.total_bytes;
                        return info;
                    }
                }
            }
        }
        if (cfg.force_tm > 0 || cur_tm == 1) break;
        cur_tm = std::max<uint32_t>(1u, cur_tm / 2u);
    }

    throw std::runtime_error("Failed to find valid LMEM tiling for Dq2MatMulConfig (" +
                             std::to_string(cfg.M) + "x" + std::to_string(cfg.K) + "x" +
                             std::to_string(cfg.N) + ")");
}

Dq2MatMulTilingInfo emit_dq2_matmul_4core(MultiCoreCmdBuffer& cmd_buf,
                                          const Dq2MatMulConfig& cfg) {
    Dq2MatMulTilingInfo tiling = plan_dq2_matmul_tiling(cfg);
    uint32_t max_core_n = *std::max_element(tiling.core_n_len, tiling.core_n_len + kCoreNum);
    LmemPlan lmem = layout_lmem(tiling.tm, tiling.tk, tiling.tn, max_core_n, cfg.K,
                                cfg.group_size, cfg.weight_bits,
                                tiling.use_decode_transpose_path,
                                tiling.preload_all_scale_zp);
    assert(lmem.total_bytes <= kLaneSize);

    const uint32_t K_bytes = (cfg.weight_bits == 4) ? (cfg.K / 2u) : cfg.K;
    const uint32_t ng_total = cfg.K / cfg.group_size;
    const bool single_k = (tiling.tk == cfg.K);

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.start_msg_id);
    }

    for (uint32_t c = 0; c < kCoreNum; ++c) {
        CoreCmdStream& st = cmd_buf.core(c);
        const uint32_t n_base = tiling.core_n_start[c];
        const uint32_t n_len = tiling.core_n_len[c];
        if (n_len == 0) continue;

        if (single_k) {
            // Fast double-buffered N-tile pipeline (K fits completely in LMEM!)
            if (tiling.preload_all_scale_zp) {
                st.emit_dma_tensor(
                    make_s2l_scale_zp(n_len, ng_total, ng_total,
                                      cfg.tag_scale_zp, cfg.offset_scale_zp,
                                      n_base, 0, lmem.q_addr[0]),
                    PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
            }

            const uint32_t num_n_tiles = div_up(n_len, tiling.tn);
            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tiling.tm) {
                const uint32_t tm = std::min(tiling.tm, cfg.M - m_off);

                // Load X slice [tm, K] once for all N-tiles of this M-tile
                st.emit_dma_tensor(
                    make_s2l_x(tm, cfg.K, cfg.K, cfg.tag_input, cfg.offset_input,
                               m_off, 0, lmem.x_addr[0]),
                    PatchRole::Input, PatchRole::None, cfg.patch_slot_id);

                auto load_n_tile = [&](uint32_t t_idx) {
                    uint32_t local_n_off = t_idx * tiling.tn;
                    uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    uint32_t buf = t_idx & 1u;
                    st.emit_dma_tensor(
                        make_s2l_weight(tn, K_bytes, K_bytes,
                                        cfg.tag_weight, cfg.offset_weight,
                                        n_base + local_n_off, 0, lmem.w_addr[buf]),
                        PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                    if (!tiling.preload_all_scale_zp) {
                        st.emit_dma_tensor(
                            make_s2l_scale_zp(tn, ng_total, ng_total,
                                              cfg.tag_scale_zp, cfg.offset_scale_zp,
                                              n_base + local_n_off, 0, lmem.q_addr[buf]),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                    }
                };

                auto store_n_tile = [&](uint32_t t_idx) {
                    uint32_t local_n_off = t_idx * tiling.tn;
                    uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    uint32_t buf = t_idx & 1u;
                    st.emit_dma_tensor(
                        make_l2s_y(tm, tn, cfg.N, lmem.y_out_addr[buf],
                                   cfg.tag_output, cfg.offset_output,
                                   m_off, n_base + local_n_off),
                        PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
                };

                // Prologue: prefetch tile 0
                load_n_tile(0);

                for (uint32_t t = 0; t < num_n_tiles; ++t) {
                    uint32_t local_n_off = t * tiling.tn;
                    uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    uint32_t buf = t & 1u;
                    uint32_t q_lmem = tiling.preload_all_scale_zp
                                          ? (lmem.q_addr[0] + (local_n_off / kNpuNum) * ng_total * 4u)
                                          : lmem.q_addr[buf];

                    st.parallel_begin();
                    if (t + 1 < num_n_tiles) load_n_tile(t + 1);
                    if (t > 0) store_n_tile(t - 1);

                    // BDC: dq2(W_raw -> DQ) + sMM2 (+ wc_ts for M==1)
                    st.emit_rq_dq(make_dq2_op(tn, cfg.K, cfg.group_size,
                                              cfg.weight_bits, cfg.weight_signed,
                                              lmem.w_addr[buf], q_lmem, lmem.dq_addr));
                    if (tiling.use_decode_transpose_path) {
                        st.emit_mm2(make_mm2_nt(tn, cfg.K, 1u,
                                                lmem.dq_addr, lmem.x_addr[0],
                                                lmem.y_t_addr, /*accumulate=*/false));
                        st.emit_cw_bc(make_wc_ts_1d(tn, lmem.y_t_addr, lmem.y_out_addr[buf]));
                    } else {
                        st.emit_mm2(make_mm2_nt(tm, cfg.K, tn,
                                                lmem.x_addr[0], lmem.dq_addr,
                                                lmem.y_out_addr[buf], /*accumulate=*/false));
                    }
                    st.parallel_end();
                }

                // Epilogue: store final tile
                store_n_tile(num_n_tiles - 1);
            }
        } else {
            // Multi-K-tile path (arbitrary huge K, e.g. K > LMEM budget):
            // Accumulates across K-tiles directly in LMEM via sMM2 opt_res_add=1,
            // with ping-pong double buffering on (X_k, W_k, Q_k)!
            const uint32_t num_n_tiles = div_up(n_len, tiling.tn);
            const uint32_t num_k_tiles = div_up(cfg.K, tiling.tk);

            for (uint32_t m_off = 0; m_off < cfg.M; m_off += tiling.tm) {
                const uint32_t tm = std::min(tiling.tm, cfg.M - m_off);

                for (uint32_t t = 0; t < num_n_tiles; ++t) {
                    const uint32_t local_n_off = t * tiling.tn;
                    const uint32_t tn = std::min(tiling.tn, n_len - local_n_off);
                    const uint32_t y_buf = t & 1u;

                    auto load_k_tile = [&](uint32_t k_idx) {
                        uint32_t k_off = k_idx * tiling.tk;
                        uint32_t tk = std::min(tiling.tk, cfg.K - k_off);
                        uint32_t tk_bytes = (cfg.weight_bits == 4) ? (tk / 2u) : tk;
                        uint32_t k_byte_off = (cfg.weight_bits == 4) ? (k_off / 2u) : k_off;
                        uint32_t ng_tile = tk / cfg.group_size;
                        uint32_t grp_off = k_off / cfg.group_size;
                        uint32_t kb = k_idx & 1u;

                        st.emit_dma_tensor(
                            make_s2l_x(tm, tk, cfg.K, cfg.tag_input, cfg.offset_input,
                                       m_off, k_off, lmem.x_addr[kb]),
                            PatchRole::Input, PatchRole::None, cfg.patch_slot_id);
                        st.emit_dma_tensor(
                            make_s2l_weight(tn, tk_bytes, K_bytes,
                                            cfg.tag_weight, cfg.offset_weight,
                                            n_base + local_n_off, k_byte_off, lmem.w_addr[kb]),
                            PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
                        st.emit_dma_tensor(
                            make_s2l_scale_zp(tn, ng_tile, ng_total,
                                              cfg.tag_scale_zp, cfg.offset_scale_zp,
                                              n_base + local_n_off, grp_off, lmem.q_addr[kb]),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                    };

                    load_k_tile(0);
                    for (uint32_t k_idx = 0; k_idx < num_k_tiles; ++k_idx) {
                        uint32_t k_off = k_idx * tiling.tk;
                        uint32_t tk = std::min(tiling.tk, cfg.K - k_off);
                        uint32_t kb = k_idx & 1u;
                        bool accum = (k_idx > 0);

                        st.parallel_begin();
                        if (k_idx + 1 < num_k_tiles) load_k_tile(k_idx + 1);
                        if (k_idx == 0 && t > 0) {
                            // Overlap storing previous N-tile's Y with first K-tile compute
                            uint32_t prev_off = (t - 1) * tiling.tn;
                            uint32_t prev_tn = std::min(tiling.tn, n_len - prev_off);
                            st.emit_dma_tensor(
                                make_l2s_y(tm, prev_tn, cfg.N, lmem.y_out_addr[(t - 1) & 1u],
                                           cfg.tag_output, cfg.offset_output,
                                           m_off, n_base + prev_off),
                                PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
                        }

                        st.emit_rq_dq(make_dq2_op(tn, tk, cfg.group_size,
                                                  cfg.weight_bits, cfg.weight_signed,
                                                  lmem.w_addr[kb], lmem.q_addr[kb], lmem.dq_addr));
                        if (tiling.use_decode_transpose_path) {
                            if (!accum) {
                                st.emit_mm2(make_mm2_nt(tn, tk, 1u,
                                                        lmem.dq_addr, lmem.x_addr[kb],
                                                        lmem.y_t_addr, /*accumulate=*/false));
                            } else {
                                st.emit_mm2(make_mm2_nt(tn, tk, 1u,
                                                        lmem.dq_addr, lmem.x_addr[kb],
                                                        lmem.y_part_addr, /*accumulate=*/false));
                                st.emit_ar(make_bf16_add_2d(tn, 1u,
                                                            lmem.y_t_addr, lmem.y_t_addr,
                                                            lmem.y_part_addr));
                            }
                            if (k_idx + 1 == num_k_tiles) {
                                st.emit_cw_bc(make_wc_ts_1d(tn, lmem.y_t_addr, lmem.y_out_addr[y_buf]));
                            }
                        } else {
                            if (!accum) {
                                st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                        lmem.x_addr[kb], lmem.dq_addr,
                                                        lmem.y_out_addr[y_buf], /*accumulate=*/false));
                            } else {
                                st.emit_mm2(make_mm2_nt(tm, tk, tn,
                                                        lmem.x_addr[kb], lmem.dq_addr,
                                                        lmem.y_part_addr, /*accumulate=*/false));
                                st.emit_ar(make_bf16_add_2d(tm, tn,
                                                            lmem.y_out_addr[y_buf],
                                                            lmem.y_out_addr[y_buf],
                                                            lmem.y_part_addr));
                            }
                        }
                        st.parallel_end();
                    }
                }

                // Store last N-tile's Y
                uint32_t last_off = (num_n_tiles - 1) * tiling.tn;
                uint32_t last_tn = std::min(tiling.tn, n_len - last_off);
                st.emit_dma_tensor(
                    make_l2s_y(tm, last_tn, cfg.N, lmem.y_out_addr[(num_n_tiles - 1) & 1u],
                               cfg.tag_output, cfg.offset_output,
                               m_off, n_base + last_off),
                    PatchRole::None, PatchRole::Output, cfg.patch_slot_id);
            }
        }
    }

    if (cfg.emit_barriers) {
        cmd_buf.emit_all_cores_barrier(cfg.end_msg_id);
    }

    return tiling;
}

MultiCoreCmdBuffer jit_dq2_matmul_4core(const Dq2MatMulConfig& cfg,
                                        Dq2MatMulTilingInfo* out_tiling) {
    MultiCoreCmdBuffer buf;
    Dq2MatMulTilingInfo t = emit_dq2_matmul_4core(buf, cfg);
    buf.finalize();
    if (out_tiling) *out_tiling = t;
    return buf;
}

} // namespace cv84x6
