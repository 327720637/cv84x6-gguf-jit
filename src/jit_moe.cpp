#include "cv84x6/jit_moe.hpp"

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

DmaTensorDesc make_s2l_scale_zp(uint32_t tn, uint32_t ng_tile, uint32_t ng_total,
                                uint8_t tag_q, uint64_t off_q,
                                uint32_t n_off, uint32_t grp_off, uint32_t dst_lmem) {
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

} // namespace

// ============================================================================
// Exact GGML-Compatible Top-K Routing + Bucketing
// ============================================================================

MoeRouteResult moe_route_tokens(const float* scores_f32,
                                uint32_t M,
                                const MoeRoutingParams& params,
                                bool scores_are_probs,
                                const float* exp_probs_bias,
                                uint32_t max_bucket_tm) {
    if (M == 0 || params.n_experts == 0 || params.top_k == 0 || params.top_k > params.n_experts) {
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

    std::vector<float> probs(E);
    std::vector<float> sel(E);
    std::vector<uint32_t> order(E);

    // Per-expert token lists for contiguous bucketing
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> exp_lists(E);

    for (uint32_t m = 0; m < M; ++m) {
        const float* row = scores_f32 + static_cast<size_t>(m) * E;
        if (scores_are_probs) {
            std::memcpy(probs.data(), row, static_cast<size_t>(E) * sizeof(float));
        } else if (params.gating_func == MoeGatingFunc::Softmax) {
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
        } else if (params.gating_func == MoeGatingFunc::Sigmoid) {
            for (uint32_t e = 0; e < E; ++e) {
                probs[e] = 1.0f / (1.0f + std::exp(-row[e]));
            }
        } else {
            // SoftmaxWeight: top-k on raw logits, then softmax over selected top-k
            std::memcpy(probs.data(), row, static_cast<size_t>(E) * sizeof(float));
        }

        if (exp_probs_bias != nullptr) {
            for (uint32_t e = 0; e < E; ++e) sel[e] = probs[e] + exp_probs_bias[e];
        } else {
            std::memcpy(sel.data(), probs.data(), static_cast<size_t>(E) * sizeof(float));
        }

        std::iota(order.begin(), order.end(), 0u);
        std::partial_sort(order.begin(), order.begin() + K, order.end(),
                          [&](uint32_t a, uint32_t b) {
                              if (sel[a] != sel[b]) return sel[a] > sel[b];
                              return a < b;
                          });

        uint32_t* id_out = res.expert_ids.data() + static_cast<size_t>(m) * K;
        float* w_out = res.expert_weights.data() + static_cast<size_t>(m) * K;
        for (uint32_t k = 0; k < K; ++k) {
            id_out[k] = order[k];
            w_out[k] = probs[order[k]];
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

        if (params.normalize_weights) {
            double sum = 0.0;
            for (uint32_t k = 0; k < K; ++k) sum += static_cast<double>(w_out[k]);
            double denom = (params.norm_eps > 0.0f)
                               ? (sum + static_cast<double>(params.norm_eps))
                               : std::max(sum, static_cast<double>(params.clamp_min));
            float inv = static_cast<float>(1.0 / denom);
            for (uint32_t k = 0; k < K; ++k) w_out[k] *= inv;
        }

        if (params.weights_scale != 0.0f && params.weights_scale != 1.0f) {
            for (uint32_t k = 0; k < K; ++k) w_out[k] *= params.weights_scale;
        }

        for (uint32_t k = 0; k < K; ++k) {
            exp_lists[id_out[k]].emplace_back(m, k);
        }
    }

    const size_t total_pairs = static_cast<size_t>(M) * K;
    res.gather_tok.resize(total_pairs);
    res.scatter_pos.resize(total_pairs);
    uint32_t row_cursor = 0;
    for (uint32_t e = 0; e < E; ++e) {
        const auto& lst = exp_lists[e];
        if (lst.empty()) continue;
        for (size_t off = 0; off < lst.size(); off += cap_tm) {
            uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(cap_tm, lst.size() - off));
            res.buckets.push_back(MoeExpertBucket{e, row_cursor, cnt});
            for (uint32_t r = 0; r < cnt; ++r) {
                uint32_t m = lst[off + r].first;
                uint32_t k = lst[off + r].second;
                res.gather_tok[row_cursor + r] = m;
                res.scatter_pos[static_cast<size_t>(m) * K + k] = row_cursor + r;
            }
            row_cursor += cnt;
        }
    }
    assert(row_cursor == total_pairs);
    return res;
}

// ============================================================================
// 4-Core Router Linear + Optional FP32 Softmax / Sigmoid Gating
// ============================================================================

uint32_t emit_moe_router_4core(MultiCoreCmdBuffer& cmd_buf, const MoeRouterConfig& cfg) {
    if (cfg.M == 0 || cfg.hidden_size == 0 || cfg.n_experts == 0 || (cfg.hidden_size % 16u) != 0) {
        throw std::invalid_argument("MoeRouterConfig: M>0, n_experts>0, hidden_size multiple of 16 required");
    }
    if (cfg.weight_is_quantized && (cfg.hidden_size % cfg.group_size) != 0) {
        throw std::invalid_argument("MoeRouterConfig: quantized router requires hidden_size % group_size == 0");
    }

    const uint32_t M = cfg.M;
    const uint32_t K = cfg.hidden_size;
    const uint32_t E = cfg.n_experts;
    const bool do_softmax = cfg.apply_gating_on_npu && (cfg.gating_func == MoeGatingFunc::Softmax);
    const bool do_sigmoid = cfg.apply_gating_on_npu && (cfg.gating_func == MoeGatingFunc::Sigmoid);
    const uint32_t p0_k = cfg.weight_is_quantized ? plane0_k_bytes(K, cfg.weight_bits) : (K * 2u);
    const uint32_t p1_k = cfg.weight_is_quantized ? plane1_k_bytes(K, cfg.weight_bits) : 0u;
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

        // Choose tk & tn that fit easily in 256 KiB/lane
        uint32_t tk = K;
        while (tk > 2048u && (tk % 2u) == 0) tk /= 2u;
        if (cfg.weight_is_quantized && (cfg.weight_bits == 5u || cfg.weight_bits == 6u)) {
            tk = std::max(256u, (tk / 256u) * 256u);
        }
        uint32_t tn = std::min<uint32_t>(max_e, 64u);
        auto calc_dec_lmem = [&](uint32_t t_n, uint32_t t_k) {
            uint32_t cur = 0;
            cur += lmem_bytes(1u, t_k, TiuPrec::Bf16); // x
            uint32_t w_b = cfg.weight_is_quantized
                               ? lmem_bytes(t_n, plane0_k_bytes(t_k, cfg.weight_bits), TiuPrec::Int8)
                               : lmem_bytes(t_n, t_k, TiuPrec::Bf16);
            cur += 2u * w_b;
            if (p1_k > 0) {
                cur += 2u * lmem_bytes(t_n, plane1_k_bytes(t_k, cfg.weight_bits), TiuPrec::Int8);
                cur += lmem_bytes(t_n, t_k, TiuPrec::Int8);
            }
            if (cfg.weight_is_quantized) {
                cur += 2u * align64(div_up(t_n, kNpuNum) * (t_k / cfg.group_size) * 4u);
                cur += lmem_bytes(t_n, t_k, TiuPrec::Bf16); // dq
            }
            cur += lmem_bytes(t_n, 1u, TiuPrec::Fp32); // yt_acc
            if (t_k < K) cur += lmem_bytes(t_n, 1u, TiuPrec::Fp32); // yt_part
            if (do_sigmoid) cur += 4u * lmem_bytes(t_n, 1u, TiuPrec::Fp32);
            return cur;
        };
        while (calc_dec_lmem(tn, tk) > kLaneSize && tn > 16u) tn /= 2u;
        while (calc_dec_lmem(tn, tk) > kLaneSize && tk > 256u) tk /= 2u;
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
            u8q_lmem = cur; cur += lmem_bytes(tn, tk, TiuPrec::Int8);
        }
        if (cfg.weight_is_quantized) {
            uint32_t q_one = align64(div_up(tn, kNpuNum) * (tk / cfg.group_size) * 4u);
            q_lmem[0] = cur; cur += q_one;
            q_lmem[1] = cur; cur += q_one;
            dq_lmem = cur; cur += lmem_bytes(tn, tk, TiuPrec::Bf16);
        }
        const uint32_t yt_acc = cur; cur += lmem_bytes(tn, 1u, TiuPrec::Fp32);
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
                                              n_abs, k_off / cfg.group_size, q_lmem[0]),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                        emit_dequant_weight_tile_lmem(st, cur_tn, cur_tk, cfg.group_size,
                                                      cfg.weight_bits, false,
                                                      w_lmem[0], whi_lmem[0], u8q_lmem, q_lmem[0], dq_lmem);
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
                        st.emit_mm2(make_mm2_nt(cur_tn, cur_tk, 1u, w_use, x_lmem, yt_acc, false, TiuPrec::Fp32));
                    } else {
                        st.emit_mm2(make_mm2_nt(cur_tn, cur_tk, 1u, w_use, x_lmem, yt_part, false, TiuPrec::Fp32));
                        emit_ar_bin(st, ArEuType::Add, TiuPrec::Fp32, cur_tn, 1u, yt_acc, yt_acc, yt_part);
                    }
                }

                if (do_sigmoid) {
                    emit_lmem_fp32_sigmoid(st, cur_tn, 1u, yt_acc, yt_acc,
                                           sig_t[0], sig_t[1], sig_t[2], sig_t[3]);
                }

                // Direct contiguous L2S from [1, cur_tn, 1, 1] F32 -> DDR [cur_tn] F32!
                st.emit_dma_tensor(
                    make_l2s_2d(cur_tn, 1u, 1u, DmaFormat::Fp32, yt_acc,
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
        tk = std::max(256u, (tk / 256u) * 256u);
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
            cur += lmem_bytes(tn, t_k, TiuPrec::Int8);
        }
        if (cfg.weight_is_quantized) {
            cur += align64(div_up(tn, kNpuNum) * (t_k / cfg.group_size) * 4u);
            cur += lmem_bytes(tn, t_k, TiuPrec::Bf16);
        }
        cur += lmem_bytes(tm, E, TiuPrec::Fp32); // y_all [tm, E] F32 (contiguous across E!)
        cur += lmem_bytes(tm, tn, TiuPrec::Fp32); // y_tile [tm, tn] F32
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
        u8q_lmem = cur; cur += lmem_bytes(chosen_tn, tk, TiuPrec::Int8);
    }
    if (cfg.weight_is_quantized) {
        q_lmem = cur; cur += align64(div_up(chosen_tn, kNpuNum) * (tk / cfg.group_size) * 4u);
        dq_lmem = cur; cur += lmem_bytes(chosen_tn, tk, TiuPrec::Bf16);
    }
    const uint32_t y_all_lmem = cur; cur += lmem_bytes(chosen_tm, E, TiuPrec::Fp32);
    const uint32_t y_tile_lmem = cur; cur += lmem_bytes(chosen_tm, chosen_tn, TiuPrec::Fp32);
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

        for (uint32_t lm = 0; lm < m_cnt; lm += chosen_tm) {
            const uint32_t tm = std::min(chosen_tm, m_cnt - lm);
            const uint32_t m_abs = m_base + lm;
            const uint32_t e_eu = f32_eu_stride(E);

            // Compute y_all[tm, E] F32 tile-by-tile along E (copying each tile into y_all slice!)
            for (uint32_t e_off = 0; e_off < E; e_off += chosen_tn) {
                const uint32_t cur_tn = std::min(chosen_tn, E - e_off);
                for (uint32_t k_off = 0; k_off < K; k_off += tk) {
                    const uint32_t cur_tk = std::min(tk, K - k_off);
                    const bool is_first_k = (k_off == 0);
                    st.emit_dma_tensor(
                        make_s2l_2d(tm, cur_tk, K, DmaFormat::Bf16,
                                    cfg.tag_input,
                                    cfg.offset_input + (static_cast<uint64_t>(m_abs) * K + k_off) * 2ULL,
                                    x_lmem),
                        PatchRole::Input, PatchRole::None, cfg.patch_slot_id);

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
                                              e_off, k_off / cfg.group_size, q_lmem),
                            PatchRole::ScaleZp, PatchRole::None, cfg.patch_slot_id);
                        emit_dequant_weight_tile_lmem(st, cur_tn, cur_tk, cfg.group_size,
                                                      cfg.weight_bits, false,
                                                      w_lmem, whi_lmem, u8q_lmem, q_lmem, dq_lmem);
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

            uint32_t out_src = y_all_lmem;
            if (do_softmax) {
                emit_lmem_fp32_softmax(st, tm, E, y_all_lmem, g_out, g_red, g_t0, g_t1, g_t2);
                out_src = g_out;
            } else if (do_sigmoid) {
                emit_lmem_fp32_sigmoid(st, tm, E, y_all_lmem, g_out, g_t0, g_t1, g_t2, g_out);
                out_src = g_out;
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
                    make_s2l_2d(1u, cur_tk, K, DmaFormat::Fp32,
                                cfg.tag_weight, cfg.offset_weight + static_cast<uint64_t>(k_off) * 4ULL,
                                w0_lmem),
                    PatchRole::Weight, PatchRole::None, cfg.patch_slot_id);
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
//   Phase 1: All active experts + optional Shared Expert FusedSwiGLU (barrier-free!)
//   Phase 2: All active experts' DownProj + In-LMEM FP32 Weighted Accum +
//            optional Gated Shared Expert DownProj + ResidualAdd2 (ONLY 2 barriers total!)
// ============================================================================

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
    auto next_msg = [&]() -> uint16_t {
        uint16_t m = msg;
        msg = static_cast<uint16_t>(0x18 + ((msg - 0x18 + 1) & 0x3F));
        return m;
    };

    if (cfg.emit_start_barrier) {
        cmd_buf.emit_all_cores_barrier(next_msg());
    }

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
        auto emit_down_accum = [&](uint32_t K_in, uint32_t bits,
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
                st.emit_dma_tensor(
                    make_s2l_scale_zp(tn, ng, ng, tag_q, off_q, n_base + local_n, 0, q_lmem[buf]));
            };

            load_w_tile(0);
            for (uint32_t t = 0; t < num_n_tiles; ++t) {
                const uint32_t local_n = t * chosen_tn;
                const uint32_t tn = std::min(chosen_tn, n_len - local_n);
                const uint32_t buf = t & 1u;

                st.parallel_begin();
                if (t + 1 < num_n_tiles) load_w_tile(t + 1);

                emit_dequant_weight_tile_lmem(st, tn, K_in, cfg.group_size, bits, false,
                                              w_lmem[buf], whi_lmem[buf], u8q_lmem, q_lmem[buf], dq_lmem);
                st.emit_mm2(make_mm2_nt(tn, K_in, 1u, dq_lmem, x_bf, yt_lmem, false, TiuPrec::Bf16));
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
            emit_down_accum(cfg.ffn_exp_size, cfg.down_bits,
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
                    st.emit_dma_tensor(
                        make_s2l_2d(1u, cur_tk, cfg.hidden_size, DmaFormat::Fp32,
                                    cfg.tag_shexp_weights,
                                    cfg.offset_shexp_gate_inp + static_cast<uint64_t>(k_off) * 4ULL,
                                    sg_wf));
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
            emit_down_accum(cfg.ffn_shexp_size, cfg.shexp_down_bits,
                            cfg.offset_shexp_swiglu,
                            cfg.tag_shexp_weights, cfg.offset_shexp_down_w,
                            cfg.tag_shexp_weights, cfg.offset_shexp_down_q,
                            /*apply_ws_scale=*/cfg.has_shared_gate);
        }

        // 4. Cast final acc_f32[1, n_len] -> BF16 and write ONCE to DDR!
        emit_ar_cast(st, TiuPrec::Bf16, TiuPrec::Fp32, 1u, n_len, res_bf, acc_f32);
        st.emit_dma_tensor(
            make_l2s_2d(1u, n_len, cfg.hidden_size, DmaFormat::Bf16,
                        res_bf, cfg.tag_act, cfg.offset_hidden + static_cast<uint64_t>(n_base) * 2ULL));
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

struct BucketTplKey {
    uint8_t kind = 0; // 0 = FusedSwiGLU, 1 = DownProj (Dq2MatMul)
    uint32_t num_cores = kCoreNum;
    uint32_t M = 0;
    uint32_t K = 0;
    uint32_t N = 0;
    uint32_t group_size = 32;
    uint32_t bits_a = 4; // gate_bits or down_bits
    uint32_t bits_b = 4; // up_bits or 0

    bool operator==(const BucketTplKey& o) const {
        return kind == o.kind && num_cores == o.num_cores && M == o.M && K == o.K && N == o.N &&
               group_size == o.group_size && bits_a == o.bits_a && bits_b == o.bits_b;
    }
};

struct BucketTplKeyHash {
    size_t operator()(const BucketTplKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.kind) * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix(k.num_cores);
        mix(k.M);
        mix(k.K);
        mix(k.N);
        mix(k.group_size);
        mix(k.bits_a);
        mix(k.bits_b);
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
            for (int side = 0; side < 2; ++side) {
                const bool is_dst = (side == 1);
                uint64_t w = 0;
                std::memcpy(&w, out.gdma_bytes.data() + off + (is_dst ? 72u : 64u), sizeof(w));
                const uint64_t addr = w & kAddrMask45;
                if (extract_tag(addr) != kTagLocalMem) {
                    const uint64_t raw_off = extract_offset(addr);
                    const uint64_t bucket = raw_off >> kTplSentinelShift;
                    if (bucket >= 1u && bucket <= num_kinds) {
                        const uint8_t kind = static_cast<uint8_t>(bucket - 1u);
                        const uint64_t rel = raw_off - tpl_sentinel_base(kind);
                        out.relocs.push_back(CoreCmdReloc{off, kind, is_dst, rel});
                    }
                }
            }
        }
    }
}

const BucketTemplate4Core& get_or_build_bucket_template(const BucketTplKey& key) {
    static std::mutex g_mu;
    static std::unordered_map<BucketTplKey, std::unique_ptr<BucketTemplate4Core>, BucketTplKeyHash> g_cache;

    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cache.find(key);
        if (it != g_cache.end()) {
            return *it->second;
        }
    }

    auto built = std::make_unique<BucketTemplate4Core>();
    MultiCoreCmdBuffer tmp(key.num_cores);
    for (uint32_t c = 0; c < key.num_cores; ++c) {
        tmp.core(c).set_record_cmd_offsets(true);
    }

    uint8_t num_kinds = 0;
    if (key.kind == 0) {
        // FusedSwiGLU: 0=input, 1=output, 2=gate_w, 3=gate_q, 4=up_w, 5=up_q
        num_kinds = 6;
        Dq2FusedSwiGluConfig fsg;
        fsg.M = key.M;
        fsg.K = key.K;
        fsg.N = key.N;
        fsg.group_size = key.group_size;
        fsg.gate_bits = key.bits_a;
        fsg.up_bits = key.bits_b;
        fsg.weight_signed = false;
        fsg.tag_input = 4;
        fsg.offset_input = tpl_sentinel_base(0);
        fsg.tag_output = 4;
        fsg.offset_output = tpl_sentinel_base(1);
        fsg.tag_weight = 9;
        fsg.tag_scale_zp = 9;
        fsg.offset_gate_w = tpl_sentinel_base(2);
        fsg.offset_gate_q = tpl_sentinel_base(3);
        fsg.offset_up_w = tpl_sentinel_base(4);
        fsg.offset_up_q = tpl_sentinel_base(5);
        fsg.emit_barriers = false;
        built->peak_lmem = emit_dq2_fused_swiglu_4core(tmp, fsg);
    } else {
        // DownProj (Dq2MatMul): 0=input, 1=output, 2=weight, 3=scale_zp
        num_kinds = 4;
        Dq2MatMulConfig dm;
        dm.M = key.M;
        dm.K = key.K;
        dm.N = key.N;
        dm.group_size = key.group_size;
        dm.weight_bits = key.bits_a;
        dm.weight_signed = false;
        dm.tag_input = 4;
        dm.offset_input = tpl_sentinel_base(0);
        dm.tag_output = 4;
        dm.offset_output = tpl_sentinel_base(1);
        dm.tag_weight = 9;
        dm.tag_scale_zp = 9;
        dm.offset_weight = tpl_sentinel_base(2);
        dm.offset_scale_zp = tpl_sentinel_base(3);
        dm.allow_k_outer_resident_y = true;
        dm.emit_barriers = false;
        auto tinfo = emit_dq2_matmul_4core(tmp, dm);
        built->peak_lmem = tinfo.peak_lmem_bytes_per_lane;
    }

    for (uint32_t c = 0; c < key.num_cores; ++c) {
        extract_core_template(tmp.core(c), num_kinds, built->cores[c]);
    }

    std::lock_guard<std::mutex> lk(g_mu);
    auto [it, ins] = g_cache.try_emplace(key, std::move(built));
    return *it->second;
}

// Persistent 3-worker pool (+ calling thread for core 0) for zero thread-spawn overhead
class Moe4CorePool {
public:
    Moe4CorePool() {
        for (uint32_t i = 0; i < kCoreNum - 1u; ++i) {
            workers_[i] = std::thread([this, idx = i]() {
                uint64_t my_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                    if (stop_) return;
                    my_gen = gen_;
                    const uint32_t active = active_cores_;
                    auto fn = fn_;
                    lk.unlock();
                    if (idx + 1u < active) {
                        fn(idx + 1u);
                        if (pending_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                            std::lock_guard<std::mutex> dlk(done_mu_);
                            done_cv_.notify_one();
                        }
                    }
                }
            });
        }
    }

    ~Moe4CorePool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            cv_.notify_all();
        }
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void run_ncore(uint32_t num_cores, const std::function<void(uint32_t)>& fn) {
        if (num_cores <= 1u) {
            fn(0u);
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = fn;
            active_cores_ = num_cores;
            pending_.store(num_cores - 1u, std::memory_order_release);
            ++gen_;
        }
        cv_.notify_all();
        fn(0u);
        if (pending_.load(std::memory_order_acquire) != 0u) {
            std::unique_lock<std::mutex> dlk(done_mu_);
            done_cv_.wait(dlk, [&]() { return pending_.load(std::memory_order_acquire) == 0u; });
        }
    }

private:
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::function<void(uint32_t)> fn_;
    uint32_t active_cores_ = kCoreNum;
    std::atomic<uint32_t> pending_{0};
    uint64_t gen_ = 0;
    bool stop_ = false;
    std::array<std::thread, kCoreNum - 1u> workers_;
};

Moe4CorePool& get_moe_4core_pool() {
    static Moe4CorePool pool;
    return pool;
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
// 4-Core Bucketed Sparse MoE FFN Prefill (M >= 1):
//   Stage 1: 4-core on-NPU Gather (norm_x[M, H] -> packed_in[M*K, H])
//   Stage 2: Barrier-free FusedSwiGLU across all active buckets + optional Shared Expert
//   Stage 3: Barrier-free DownProj across all active buckets + optional Shared Expert
//   Stage 4: 4-core FP32 Weighted Scatter-Reduce + optional Gated Shared Expert + ResidualAdd2
//   Uses bit-exact cached bucket templates + 4-core parallel host assembly!
// ============================================================================

uint32_t emit_moe_ffn_prefill_4core(MultiCoreCmdBuffer& cmd_buf,
                                    const MoeFfnPrefillConfig& cfg,
                                    const MoeRouteResult& route) {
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
    const uint16_t msg_after_gather = next_msg();
    const uint16_t msg_after_swiglu = next_msg();
    const uint16_t msg_after_down = next_msg();
    const uint16_t msg_end = cfg.emit_end_barrier ? next_msg() : 0u;
    const uint8_t total_engines = cmd_buf.total_engines();

    uint32_t peak_lmem = 0;
    const uint32_t H = cfg.hidden_size;
    const uint32_t P = cfg.M * route.top_k;

    // Pre-lookup cached templates for all active buckets (+ optional shared expert)
    std::vector<const BucketTemplate4Core*> swiglu_tpls(route.buckets.size(), nullptr);
    std::vector<const BucketTemplate4Core*> down_tpls(route.buckets.size(), nullptr);
    for (size_t bi = 0; bi < route.buckets.size(); ++bi) {
        const auto& bk = route.buckets[bi];
        swiglu_tpls[bi] = &get_or_build_bucket_template(
            BucketTplKey{0, num_cores, bk.count, H, cfg.ffn_exp_size, cfg.group_size, cfg.gate_bits, cfg.up_bits});
        down_tpls[bi] = &get_or_build_bucket_template(
            BucketTplKey{1, num_cores, bk.count, cfg.ffn_exp_size, H, cfg.group_size, cfg.down_bits, 0});
        peak_lmem = std::max(peak_lmem, swiglu_tpls[bi]->peak_lmem);
        peak_lmem = std::max(peak_lmem, down_tpls[bi]->peak_lmem);
    }

    const BucketTemplate4Core* sh_swiglu_tpl = nullptr;
    const BucketTemplate4Core* sh_down_tpl = nullptr;
    MultiCoreCmdBuffer sh_gate_cmd(num_cores);
    if (cfg.has_shared_expert) {
        sh_swiglu_tpl = &get_or_build_bucket_template(
            BucketTplKey{0, num_cores, cfg.M, H, cfg.ffn_shexp_size, cfg.group_size,
                         cfg.shexp_gate_bits, cfg.shexp_up_bits});
        sh_down_tpl = &get_or_build_bucket_template(
            BucketTplKey{1, num_cores, cfg.M, cfg.ffn_shexp_size, H, cfg.group_size, cfg.shexp_down_bits, 0});
        peak_lmem = std::max(peak_lmem, sh_swiglu_tpl->peak_lmem);
        peak_lmem = std::max(peak_lmem, sh_down_tpl->peak_lmem);
    }

    // Gather & Scatter-Reduce layout parameters
    const uint32_t h_eu = bf16_eu_stride(H);
    const uint32_t row_bytes = align64(h_eu * 2u);
    const uint32_t batch_rows = std::max<uint32_t>(1u, std::min<uint32_t>(32u, kLaneSize / row_bytes));
    peak_lmem = std::max(peak_lmem, batch_rows * row_bytes);

    uint32_t p_start[kCoreNum] = {0}, p_len[kCoreNum] = {0};
    partition_cores(P, num_cores, p_start, p_len, /*prefer_multiple_16=*/false);

    const uint32_t w_tile = std::min<uint32_t>(H, 2048u);
    uint32_t sr_cur = 0;
    const uint32_t acc_f = sr_cur;  sr_cur += lmem_bytes(1u, w_tile, TiuPrec::Fp32);
    const uint32_t tmp_bf = sr_cur; sr_cur += lmem_bytes(1u, w_tile, TiuPrec::Bf16);
    const uint32_t tmp_f = sr_cur;  sr_cur += lmem_bytes(1u, w_tile, TiuPrec::Fp32);
    const uint32_t sg_s = sr_cur;   sr_cur += lmem_bytes(1u, 1u, TiuPrec::Fp32);
    peak_lmem = std::max(peak_lmem, sr_cur);

    uint32_t m_start[kCoreNum] = {0}, m_len[kCoreNum] = {0};
    partition_cores(cfg.M, num_cores, m_start, m_len, /*prefer_multiple_16=*/false);

    // Pre-build tiny shared-gate stream once (if needed) as a template per core
    std::array<CoreCmdTemplate, kCoreNum> sh_gate_tpls;
    if (cfg.has_shared_expert && cfg.has_shared_gate) {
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
        sg.tag_output = cfg.tag_act;
        sg.offset_output = cfg.offset_shexp_gate_f;
        sg.emit_end_barrier = false;
        peak_lmem = std::max(peak_lmem, emit_moe_shared_gate_4core(sh_gate_cmd, sg));
        for (uint32_t c = 0; c < num_cores; ++c) {
            extract_core_template(sh_gate_cmd.core(c), /*num_kinds=*/0, sh_gate_tpls[c]);
        }
    }

    // Pre-encode Stage 1 (Gather) & Stage 4 (Scatter-Reduce) micro-descriptors ONCE
    // so the inner token loops do zero BitWriter work (memcpy + 1-word patch only!).
    const auto s1_s2l_base = make_s2l_2d(1u, H, H, DmaFormat::Bf16, cfg.tag_act, 0u, 0u).encode();
    auto make_s1_l2s_raw = [&](uint32_t cur_b) {
        DmaTensorDesc d;
        d.stride_enable = 1;
        d.src_data_format = DmaFormat::Bf16;
        d.src_nsize = static_cast<uint16_t>(cur_b);
        d.src_csize = 1;
        d.src_hsize = 1;
        d.src_wsize = static_cast<uint16_t>(H);
        d.src_nstride = row_bytes / 2u;
        d.src_cstride = h_eu;
        d.src_hstride = h_eu;
        d.src_wstride = 1;
        d.dst_nsize = static_cast<uint16_t>(cur_b);
        d.dst_csize = 1;
        d.dst_hsize = 1;
        d.dst_wsize = static_cast<uint16_t>(H);
        d.dst_nstride = H;
        d.dst_cstride = H;
        d.dst_hstride = H;
        d.dst_wstride = 1;
        d.src_addr = make_lmem_dma_addr(0u);
        d.dst_addr = make_tagged_addr(cfg.tag_act, 0u);
        return d.encode();
    };
    const auto s1_l2s_full = make_s1_l2s_raw(batch_rows);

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
    for (uint32_t w_off = 0; w_off < H; w_off += w_tile) {
        const uint32_t wt = std::min(w_tile, H - w_off);
        Stage4TileRaw tr;
        tr.w_off = w_off;
        tr.s2l_bf = make_s2l_2d(1u, wt, H, DmaFormat::Bf16, cfg.tag_act, 0u, tmp_bf).encode();
        tr.l2s_bf = make_l2s_2d(1u, wt, H, DmaFormat::Bf16, tmp_bf, cfg.tag_act, 0u).encode();
        auto cap_ar = [](auto&& emit_fn) {
            CoreCmdStream cs(0);
            emit_fn(cs);
            std::array<uint8_t, ArDesc::kSize> out{};
            std::memcpy(out.data(), cs.bdc_bytes().data(), ArDesc::kSize);
            return out;
        };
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

    auto assemble_core = [&](uint32_t c) {
        CoreCmdStream& st = cmd_buf.core(c);

        // Pre-reserve exact byte capacities for zero reallocation!
        size_t est_bdc = 4096u + static_cast<size_t>(m_len[c]) * s4_tiles.size() * (route.top_k * 3u + 6u) * 64u;
        size_t est_gdma = 4096u + static_cast<size_t>(p_len[c]) * 112u +
                          static_cast<size_t>(m_len[c]) * s4_tiles.size() * (route.top_k + 4u) * 96u;
        for (size_t bi = 0; bi < route.buckets.size(); ++bi) {
            est_bdc += swiglu_tpls[bi]->cores[c].bdc_bytes.size() +
                       down_tpls[bi]->cores[c].bdc_bytes.size();
            est_gdma += swiglu_tpls[bi]->cores[c].gdma_bytes.size() +
                        down_tpls[bi]->cores[c].gdma_bytes.size();
        }
        if (sh_swiglu_tpl) {
            est_bdc += sh_swiglu_tpl->cores[c].bdc_bytes.size() + sh_down_tpl->cores[c].bdc_bytes.size() +
                       sh_gate_tpls[c].bdc_bytes.size();
            est_gdma += sh_swiglu_tpl->cores[c].gdma_bytes.size() + sh_down_tpl->cores[c].gdma_bytes.size() +
                        sh_gate_tpls[c].gdma_bytes.size();
        }
        st.reserve_bytes(st.bdc_bytes().size() + est_bdc, st.gdma_bytes().size() + est_gdma);

        auto emit_core_barrier = [&](uint16_t raw_msg) {
            if (num_cores > 1u) {
                st.emit_msg_sync(cmd_buf.map_msg_id(raw_msg), total_engines);
            }
        };

        if (cfg.emit_start_barrier) {
            emit_core_barrier(msg_start);
        }

        // Stage 1: Gather (fast pre-encoded descriptors!)
        const uint32_t pb = p_start[c];
        const uint32_t pl = p_len[c];
        std::array<uint8_t, DmaTensorDesc::kSize> dma_tmp{};
        for (uint32_t off = 0; off < pl; off += batch_rows) {
            const uint32_t cur_b = std::min(batch_rows, pl - off);
            dma_tmp = s1_s2l_base;
            for (uint32_t r = 0; r < cur_b; ++r) {
                const uint32_t tok = route.gather_tok[pb + off + r];
                patch_dma_addr64(dma_tmp.data(), false,
                                 make_tagged_addr(cfg.tag_act,
                                                  cfg.offset_norm_x + static_cast<uint64_t>(tok) * H * 2ULL));
                patch_dma_addr64(dma_tmp.data(), true, make_lmem_dma_addr(r * row_bytes));
                st.emit_raw_gdma_dep(dma_tmp.data(), DmaTensorDesc::kSize);
            }
            auto l2s_raw = (cur_b == batch_rows) ? s1_l2s_full : make_s1_l2s_raw(cur_b);
            patch_dma_addr64(l2s_raw.data(), true,
                             make_tagged_addr(cfg.tag_act,
                                              cfg.offset_packed_in + static_cast<uint64_t>(pb + off) * H * 2ULL));
            st.emit_raw_gdma_dep(l2s_raw.data(), DmaTensorDesc::kSize);
        }
        emit_core_barrier(msg_after_gather);

        // Stage 2: Barrier-free FusedSwiGLU via cached bit-exact templates!
        const uint8_t sw_tags[6] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights,
                                    cfg.tag_weights, cfg.tag_weights, cfg.tag_weights};
        for (size_t bi = 0; bi < route.buckets.size(); ++bi) {
            const auto& bk = route.buckets[bi];
            const uint64_t e = bk.expert_id;
            const uint64_t sw_bases[6] = {
                cfg.offset_packed_in + static_cast<uint64_t>(bk.row_offset) * H * 2ULL,
                cfg.offset_packed_swiglu + static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size * 2ULL,
                cfg.base_gate_w + e * cfg.stride_gate,
                cfg.base_gate_q + e * cfg.stride_gate,
                cfg.base_up_w + e * cfg.stride_up,
                cfg.base_up_q + e * cfg.stride_up,
            };
            st.append_template(swiglu_tpls[bi]->cores[c], sw_tags, sw_bases);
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
            st.append_template(sh_swiglu_tpl->cores[c], sw_tags, sh_bases);
            if (cfg.has_shared_gate) {
                st.append_template(sh_gate_tpls[c], nullptr, nullptr);
            }
        }
        emit_core_barrier(msg_after_swiglu);

        // Stage 3: Barrier-free DownProj via cached bit-exact templates!
        const uint8_t dn_tags[4] = {cfg.tag_act, cfg.tag_act, cfg.tag_weights, cfg.tag_weights};
        for (size_t bi = 0; bi < route.buckets.size(); ++bi) {
            const auto& bk = route.buckets[bi];
            const uint64_t e = bk.expert_id;
            const uint64_t dn_bases[4] = {
                cfg.offset_packed_swiglu + static_cast<uint64_t>(bk.row_offset) * cfg.ffn_exp_size * 2ULL,
                cfg.offset_packed_out + static_cast<uint64_t>(bk.row_offset) * H * 2ULL,
                cfg.base_down_w + e * cfg.stride_down,
                cfg.base_down_q + e * cfg.stride_down,
            };
            st.append_template(down_tpls[bi]->cores[c], dn_tags, dn_bases);
        }
        if (sh_down_tpl) {
            const uint64_t sh_dn_bases[4] = {
                cfg.offset_shexp_swiglu,
                cfg.offset_shexp_out,
                cfg.offset_shexp_down_w,
                cfg.offset_shexp_down_q,
            };
            st.append_template(sh_down_tpl->cores[c], dn_tags, sh_dn_bases);
        }
        emit_core_barrier(msg_after_down);

        // Stage 4: FP32 Weighted Scatter-Reduce + Shared Expert + ResidualAdd2
        //   Fast pre-encoded descriptors (zero BitWriter inside token loop!)
        const uint32_t mb = m_start[c];
        const uint32_t ml = m_len[c];
        std::array<uint8_t, ArDesc::kSize> ar_tmp{};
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

        if (cfg.emit_end_barrier) {
            emit_core_barrier(msg_end);
        }
    };

    if (num_cores > 1u && (route.buckets.size() >= 8u || cfg.M >= 32u)) {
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
                                         uint32_t ffn_shexp_size) {
    MoeScratchLayout l;
    uint64_t cur = 0;
    auto alloc_bf16 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 2ULL), 4096u);
        return off;
    };
    auto alloc_f32 = [&](uint64_t elems) {
        uint64_t off = cur;
        cur += align_up_sz(static_cast<size_t>(elems * 4ULL), 4096u);
        return off;
    };
    const uint64_t P = static_cast<uint64_t>(M) * top_k;
    l.packed_swiglu = alloc_bf16(P * ffn_exp_size);
    l.packed_in = alloc_bf16(P * hidden_size);
    l.packed_out = alloc_bf16(P * hidden_size);
    if (ffn_shexp_size > 0) {
        l.shexp_swiglu = alloc_bf16(static_cast<uint64_t>(M) * ffn_shexp_size);
        l.shexp_out = alloc_bf16(static_cast<uint64_t>(M) * hidden_size);
        l.shexp_gate_f = alloc_f32(M);
    }
    l.total_bytes = cur;
    return l;
}

} // namespace cv84x6
