#include "isa_emulator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>

namespace cv84x6 {

namespace {

inline void fill_nan_poison(uint8_t* buf, size_t bytes) {
    const uint32_t pat = kEmuPoisonU32;
    size_t i = 0;
    for (; i + 4u <= bytes; i += 4u) {
        std::memcpy(buf + i, &pat, 4u);
    }
    for (; i < bytes; ++i) {
        buf[i] = static_cast<uint8_t>((i & 1u) ? 0x7Fu : 0xC0u);
    }
}

inline uint32_t eu_elems_for_bits(uint32_t bits) {
    return (kEuBytes * 8u) / bits;
}

struct CoreLmem {
    // 16 lanes x 256 KiB = 4 MiB per core
    std::vector<uint8_t> mem;

    CoreLmem() : mem(kLmemSize, 0) {}

    void poison() {
        fill_nan_poison(mem.data(), mem.size());
    }

    bool access(uint32_t lane, uint64_t lane_byte_off, size_t bytes,
                uint8_t*& ptr, std::string& err) {
        if (lane >= kNpuNum) {
            err = "LMEM lane OOB: lane=" + std::to_string(lane);
            return false;
        }
        if (lane_byte_off + bytes > kLaneSize) {
            std::ostringstream oss;
            oss << "LMEM OOB: lane=" << lane << " off=" << lane_byte_off
                << " bytes=" << bytes << " > kLaneSize(" << kLaneSize << ")";
            err = oss.str();
            return false;
        }
        ptr = mem.data() + static_cast<size_t>(lane) * kLaneSize + static_cast<size_t>(lane_byte_off);
        return true;
    }

    bool read_elem_bits(uint32_t local_addr, uint64_t c_idx, uint64_t elem_off_in_lane,
                        uint32_t bits, uint32_t& out_raw, std::string& err) {
        if (local_addr >= kLmemSize) {
            err = "LMEM local_addr OOB: " + std::to_string(local_addr);
            return false;
        }
        const uint32_t start_lane = local_addr / kLaneSize;
        const uint64_t lane_off = local_addr % kLaneSize;
        const uint32_t lane = static_cast<uint32_t>((start_lane + c_idx) % kNpuNum);
        if (bits == 4u) {
            const uint64_t byte_off = lane_off + (elem_off_in_lane >> 1);
            uint8_t* p = nullptr;
            if (!access(lane, byte_off, 1u, p, err)) return false;
            out_raw = (elem_off_in_lane & 1ULL) ? ((*p >> 4) & 0xFu) : (*p & 0xFu);
            return true;
        }
        const size_t nbytes = bits / 8u;
        const uint64_t byte_off = lane_off + elem_off_in_lane * nbytes;
        uint8_t* p = nullptr;
        if (!access(lane, byte_off, nbytes, p, err)) return false;
        out_raw = 0u;
        std::memcpy(&out_raw, p, nbytes);
        return true;
    }

    bool write_elem_bits(uint32_t local_addr, uint64_t c_idx, uint64_t elem_off_in_lane,
                         uint32_t bits, uint32_t raw_val, std::string& err) {
        if (local_addr >= kLmemSize) {
            err = "LMEM local_addr OOB: " + std::to_string(local_addr);
            return false;
        }
        const uint32_t start_lane = local_addr / kLaneSize;
        const uint64_t lane_off = local_addr % kLaneSize;
        const uint32_t lane = static_cast<uint32_t>((start_lane + c_idx) % kNpuNum);
        if (bits == 4u) {
            const uint64_t byte_off = lane_off + (elem_off_in_lane >> 1);
            uint8_t* p = nullptr;
            if (!access(lane, byte_off, 1u, p, err)) return false;
            if (elem_off_in_lane & 1ULL) {
                *p = static_cast<uint8_t>((*p & 0x0Fu) | ((raw_val & 0x0Fu) << 4));
            } else {
                *p = static_cast<uint8_t>((*p & 0xF0u) | (raw_val & 0x0Fu));
            }
            return true;
        }
        const size_t nbytes = bits / 8u;
        const uint64_t byte_off = lane_off + elem_off_in_lane * nbytes;
        uint8_t* p = nullptr;
        if (!access(lane, byte_off, nbytes, p, err)) return false;
        std::memcpy(p, &raw_val, nbytes);
        return true;
    }
};

struct TensorStrides {
    uint64_t n = 0;
    uint64_t c = 0;
    uint64_t h = 0;
    uint64_t w = 1;
};

TensorStrides resolve_tiu_strides(ShortStride mode, uint32_t c, uint32_t h, uint32_t w,
                                  uint32_t bits, uint32_t local_addr,
                                  uint32_t un, uint32_t uc, uint32_t uh, uint32_t uw) {
    TensorStrides s;
    const uint32_t start_lane = (local_addr < kLmemSize) ? (local_addr / kLaneSize) : 0u;
    const uint64_t c_blocks = div_up(start_lane + c, kNpuNum);
    if (mode == ShortStride::UserStride) {
        s.n = un; s.c = uc; s.h = uh; s.w = uw;
        return s;
    }
    if (mode == ShortStride::Compact) {
        s.w = 1;
        s.h = w;
        s.c = static_cast<uint64_t>(h) * w;
        s.n = c_blocks * s.c;
        return s;
    }
    const uint64_t eu = eu_elems_for_bits(bits);
    const uint64_t hw_eu = align_up_sz(static_cast<size_t>(h) * w, static_cast<size_t>(eu));
    s.w = 1;
    s.h = w;
    s.c = hw_eu;
    s.n = c_blocks * hw_eu;
    return s;
}

inline uint64_t lmem_elem_offset(uint32_t local_addr, uint32_t n, uint32_t c, uint32_t h, uint32_t w,
                                 const TensorStrides& s) {
    const uint32_t start_lane = local_addr / kLaneSize;
    const uint64_t c_block = (start_lane + c) / kNpuNum;
    return static_cast<uint64_t>(n) * s.n + c_block * s.c +
           static_cast<uint64_t>(h) * s.h + static_cast<uint64_t>(w) * s.w;
}

inline float raw_to_float(uint32_t raw, TiuPrec prec, uint8_t is_signed) {
    switch (prec) {
        case TiuPrec::Fp32: {
            float f = 0.0f;
            std::memcpy(&f, &raw, 4u);
            return f;
        }
        case TiuPrec::Bf16:
            return bf16_to_f32(static_cast<uint16_t>(raw & 0xFFFFu));
        case TiuPrec::Int32:
            return is_signed ? static_cast<float>(static_cast<int32_t>(raw))
                             : static_cast<float>(raw);
        case TiuPrec::Int16:
            return is_signed ? static_cast<float>(static_cast<int16_t>(raw & 0xFFFFu))
                             : static_cast<float>(static_cast<uint16_t>(raw & 0xFFFFu));
        case TiuPrec::Int8:
            return is_signed ? static_cast<float>(static_cast<int8_t>(raw & 0xFFu))
                             : static_cast<float>(static_cast<uint8_t>(raw & 0xFFu));
        case TiuPrec::Int4: {
            uint8_t v = static_cast<uint8_t>(raw & 0x0Fu);
            if (is_signed && (v & 0x08u)) {
                return static_cast<float>(static_cast<int8_t>(v | 0xF0u));
            }
            return static_cast<float>(v);
        }
        default:
            return 0.0f;
    }
}

inline int64_t raw_to_int64(uint32_t raw, TiuPrec prec, uint8_t is_signed) {
    switch (prec) {
        case TiuPrec::Int32:
            return is_signed ? static_cast<int64_t>(static_cast<int32_t>(raw))
                             : static_cast<int64_t>(raw);
        case TiuPrec::Int16:
            return is_signed ? static_cast<int64_t>(static_cast<int16_t>(raw & 0xFFFFu))
                             : static_cast<int64_t>(static_cast<uint16_t>(raw & 0xFFFFu));
        case TiuPrec::Int8:
            return is_signed ? static_cast<int64_t>(static_cast<int8_t>(raw & 0xFFu))
                             : static_cast<int64_t>(static_cast<uint8_t>(raw & 0xFFu));
        case TiuPrec::Int4: {
            uint8_t v = static_cast<uint8_t>(raw & 0x0Fu);
            if (is_signed && (v & 0x08u)) return static_cast<int8_t>(v | 0xF0u);
            return static_cast<int64_t>(v);
        }
        default:
            return static_cast<int64_t>(std::nearbyintf(raw_to_float(raw, prec, is_signed)));
    }
}

inline uint32_t float_to_raw(float v, TiuPrec prec, uint8_t is_signed) {
    switch (prec) {
        case TiuPrec::Fp32: {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4u);
            return u;
        }
        case TiuPrec::Bf16:
            return static_cast<uint32_t>(f32_to_bf16(v));
        case TiuPrec::Int32: {
            if (std::isnan(v)) return 0u;
            double r = std::nearbyint(static_cast<double>(v));
            if (is_signed) {
                r = std::max<double>(static_cast<double>(INT32_MIN),
                                     std::min<double>(static_cast<double>(INT32_MAX), r));
                return static_cast<uint32_t>(static_cast<int32_t>(r));
            }
            r = std::max<double>(0.0, std::min<double>(static_cast<double>(UINT32_MAX), r));
            return static_cast<uint32_t>(r);
        }
        case TiuPrec::Int16: {
            double r = std::nearbyint(static_cast<double>(v));
            if (is_signed) {
                r = std::max<double>(INT16_MIN, std::min<double>(INT16_MAX, r));
                return static_cast<uint16_t>(static_cast<int16_t>(r));
            }
            r = std::max<double>(0.0, std::min<double>(UINT16_MAX, r));
            return static_cast<uint16_t>(r);
        }
        case TiuPrec::Int8: {
            double r = std::nearbyint(static_cast<double>(v));
            if (is_signed) {
                r = std::max<double>(INT8_MIN, std::min<double>(INT8_MAX, r));
                return static_cast<uint8_t>(static_cast<int8_t>(r));
            }
            r = std::max<double>(0.0, std::min<double>(UINT8_MAX, r));
            return static_cast<uint8_t>(r);
        }
        default:
            return 0u;
    }
}

inline uint32_t int64_to_raw(int64_t v, TiuPrec prec) {
    switch (prec) {
        case TiuPrec::Int32: return static_cast<uint32_t>(v);
        case TiuPrec::Int16: return static_cast<uint32_t>(v & 0xFFFFLL);
        case TiuPrec::Int8:  return static_cast<uint32_t>(v & 0xFFLL);
        case TiuPrec::Int4:  return static_cast<uint32_t>(v & 0x0FLL);
        default: return 0u;
    }
}

inline bool is_float_prec(TiuPrec p) {
    return p == TiuPrec::Fp32 || p == TiuPrec::Bf16;
}

bool exec_bdc_op(const DecodedBdc& cmd, CoreLmem& lmem, std::string& err) {
    switch (cmd.kind) {
        case BdcKind::Sys:
            return true;

        case BdcKind::RqDq: {
            const auto& d = cmd.rq_dq;
            if (d.tsk_eu_typ != RqDqEuType::Dq2) {
                err = "Unsupported RqDq eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                return false;
            }
            const uint32_t gsize = 32u << d.opd2_n_str;
            const uint32_t ng = std::max<uint32_t>(1u, d.res0_w / gsize);
            const uint32_t opd0_bits = tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t res_bits = tiu_prec_bits(d.opt_res0_prec);
            const auto s_opd0 = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                    opd0_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_q = resolve_tiu_strides(ShortStride::Compact, d.res0_c, d.res0_h, ng,
                                                 32u, d.opd1_addr, 0, 0, 0, 0);
            const auto s_res = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                   res_bits, d.res0_addr, 0, 0, 0, 0);
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t g = 0; g < ng; ++g) {
                            uint32_t sz_raw = 0;
                            if (!lmem.read_elem_bits(d.opd1_addr, c,
                                                     lmem_elem_offset(d.opd1_addr, n, c, h, g, s_q),
                                                     32u, sz_raw, err)) {
                                return false;
                            }
                            const float zp = bf16_to_f32(static_cast<uint16_t>(sz_raw & 0xFFFFu));
                            const float sc = bf16_to_f32(static_cast<uint16_t>((sz_raw >> 16) & 0xFFFFu));
                            const uint32_t w0 = g * gsize;
                            const uint32_t w1 = std::min<uint32_t>(d.res0_w, w0 + gsize);
                            for (uint32_t w = w0; w < w1; ++w) {
                                uint32_t q_raw = 0;
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_opd0),
                                                         opd0_bits, q_raw, err)) {
                                    return false;
                                }
                                const float qf = raw_to_float(q_raw, d.opt_opd0_prec, d.opt_opd0_sign);
                                const float val = (qf - zp) * sc;
                                const uint32_t out_raw = float_to_raw(val, d.opt_res0_prec, d.opt_res0_sign);
                                if (!lmem.write_elem_bits(d.res0_addr, c,
                                                          lmem_elem_offset(d.res0_addr, n, c, h, w, s_res),
                                                          res_bits, out_raw, err)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
            return true;
        }

        case BdcKind::Mm2: {
            const auto& d = cmd.mm2;
            const uint32_t M = d.res0_c;
            const uint32_t N = d.res0_w;
            uint32_t K = 0;
            uint32_t a_c = 0, a_w = 0;
            if (d.tsk_eu_typ == Mm2EuType::NT) {
                K = d.opd1_w;
                a_c = M; a_w = K;
            } else if (d.tsk_eu_typ == Mm2EuType::NN) {
                K = d.opd1_c;
                a_c = M; a_w = K;
            } else if (d.tsk_eu_typ == Mm2EuType::TT) {
                K = d.opd1_w;
                a_c = K; a_w = M;
            } else {
                err = "Unsupported Mm2 eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                return false;
            }
            const uint32_t a_bits = tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t b_bits = tiu_prec_bits(d.opt_opd1_prec);
            const uint32_t r_bits = tiu_prec_bits(d.opt_res0_prec);
            const auto s_a = resolve_tiu_strides(ShortStride::AlignEu, a_c, 1, a_w, a_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_b = resolve_tiu_strides(ShortStride::AlignEu, d.opd1_c, 1, d.opd1_w, b_bits, d.opd1_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(ShortStride::AlignEu, M, 1, N, r_bits, d.res0_addr, 0, 0, 0, 0);

            std::vector<float> A(static_cast<size_t>(a_c) * a_w);
            for (uint32_t r = 0; r < a_c; ++r) {
                for (uint32_t c = 0; c < a_w; ++c) {
                    uint32_t raw = 0;
                    if (!lmem.read_elem_bits(d.opd0_addr, r,
                                             lmem_elem_offset(d.opd0_addr, 0, r, 0, c, s_a),
                                             a_bits, raw, err)) {
                        return false;
                    }
                    A[static_cast<size_t>(r) * a_w + c] = raw_to_float(raw, d.opt_opd0_prec, d.opt_opd0_sign);
                }
            }
            std::vector<float> B(static_cast<size_t>(d.opd1_c) * d.opd1_w);
            for (uint32_t r = 0; r < d.opd1_c; ++r) {
                for (uint32_t c = 0; c < d.opd1_w; ++c) {
                    uint32_t raw = 0;
                    if (!lmem.read_elem_bits(d.opd1_addr, r,
                                             lmem_elem_offset(d.opd1_addr, 0, r, 0, c, s_b),
                                             b_bits, raw, err)) {
                        return false;
                    }
                    B[static_cast<size_t>(r) * d.opd1_w + c] = raw_to_float(raw, d.opt_opd1_prec, d.opt_opd1_sign);
                }
            }
            std::vector<float> bias;
            if (!d.opt_opd2_const) {
                bias.resize(N, 0.0f);
                const uint32_t p_bits = tiu_prec_bits(d.opt_opd2_prec);
                const auto s_p = resolve_tiu_strides(ShortStride::AlignEu, 1, 1, N, p_bits, d.opd2_addr, 0, 0, 0, 0);
                for (uint32_t j = 0; j < N; ++j) {
                    uint32_t raw = 0;
                    if (!lmem.read_elem_bits(d.opd2_addr, 0,
                                             lmem_elem_offset(d.opd2_addr, 0, 0, 0, j, s_p),
                                             p_bits, raw, err)) {
                        return false;
                    }
                    bias[j] = raw_to_float(raw, d.opt_opd2_prec, d.opt_opd2_sign);
                }
            }
            for (uint32_t i = 0; i < M; ++i) {
                for (uint32_t j = 0; j < N; ++j) {
                    float acc = 0.0f;
                    if (d.opt_res_add) {
                        uint32_t raw = 0;
                        if (!lmem.read_elem_bits(d.res0_addr, i,
                                                 lmem_elem_offset(d.res0_addr, 0, i, 0, j, s_r),
                                                 r_bits, raw, err)) {
                            return false;
                        }
                        acc = raw_to_float(raw, d.opt_res0_prec, d.opt_res0_sign);
                    }
                    if (!bias.empty()) acc += bias[j];
                    if (d.tsk_eu_typ == Mm2EuType::NT) {
                        const float* ar = A.data() + static_cast<size_t>(i) * K;
                        const float* br = B.data() + static_cast<size_t>(j) * K;
                        for (uint32_t k = 0; k < K; ++k) acc += ar[k] * br[k];
                    } else if (d.tsk_eu_typ == Mm2EuType::NN) {
                        const float* ar = A.data() + static_cast<size_t>(i) * K;
                        for (uint32_t k = 0; k < K; ++k) acc += ar[k] * B[static_cast<size_t>(k) * N + j];
                    } else { // TT
                        const float* br = B.data() + static_cast<size_t>(j) * K;
                        for (uint32_t k = 0; k < K; ++k) acc += A[static_cast<size_t>(k) * M + i] * br[k];
                    }
                    if (d.opt_relu && acc < 0.0f) acc = 0.0f;
                    const uint32_t out_raw = float_to_raw(acc, d.opt_res0_prec, d.opt_res0_sign);
                    if (!lmem.write_elem_bits(d.res0_addr, i,
                                              lmem_elem_offset(d.res0_addr, 0, i, 0, j, s_r),
                                              r_bits, out_raw, err)) {
                        return false;
                    }
                }
            }
            return true;
        }

        case BdcKind::CwBc: {
            const auto& d = cmd.cw_bc;
            const uint32_t bits = tiu_prec_bits(d.opt_res0_prec);
            const auto s_in = resolve_tiu_strides(ShortStride::AlignEu, d.opd0_c, d.res0_h, d.opd0_w,
                                                  bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_out = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                   bits, d.res0_addr, 0, 0, 0, 0);
            if (d.tsk_eu_typ == CwBcEuType::WcTs || d.tsk_eu_typ == CwBcEuType::CwTs) {
                std::vector<uint32_t> tmp(static_cast<size_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w);
                size_t idx = 0;
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t c = 0; c < d.res0_c; ++c) {
                        for (uint32_t h = 0; h < d.res0_h; ++h) {
                            for (uint32_t w = 0; w < d.res0_w; ++w) {
                                uint32_t raw = 0;
                                if (!lmem.read_elem_bits(d.opd0_addr, w,
                                                         lmem_elem_offset(d.opd0_addr, n, w, h, c, s_in),
                                                         bits, raw, err)) {
                                    return false;
                                }
                                tmp[idx++] = raw;
                            }
                        }
                    }
                }
                idx = 0;
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t c = 0; c < d.res0_c; ++c) {
                        for (uint32_t h = 0; h < d.res0_h; ++h) {
                            for (uint32_t w = 0; w < d.res0_w; ++w) {
                                if (!lmem.write_elem_bits(d.res0_addr, c,
                                                          lmem_elem_offset(d.res0_addr, n, c, h, w, s_out),
                                                          bits, tmp[idx++], err)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
                return true;
            }
            if (d.tsk_eu_typ == CwBcEuType::LBc || d.tsk_eu_typ == CwBcEuType::SBc ||
                d.tsk_eu_typ == CwBcEuType::LCopy) {
                for (uint32_t n = 0; n < d.res0_n; ++n) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t src_c_default = 0;
                            uint32_t lane0_raw = 0;
                            if (d.tsk_eu_typ != CwBcEuType::LCopy) {
                                if (!lmem.read_elem_bits(d.opd0_addr, src_c_default,
                                                         lmem_elem_offset(d.opd0_addr, n, src_c_default, h, w, s_in),
                                                         bits, lane0_raw, err)) {
                                    return false;
                                }
                            }
                            for (uint32_t c = 0; c < d.res0_c; ++c) {
                                uint32_t val = lane0_raw;
                                if (d.tsk_eu_typ == CwBcEuType::LCopy) {
                                    if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                             lmem_elem_offset(d.opd0_addr, n, c, h, w, s_in),
                                                             bits, val, err)) {
                                        return false;
                                    }
                                }
                                if (!lmem.write_elem_bits(d.res0_addr, c,
                                                          lmem_elem_offset(d.res0_addr, n, c, h, w, s_out),
                                                          bits, val, err)) {
                                    return false;
                                }
                            }
                        }
                    }
                }
                return true;
            }
            err = "Unsupported CwBc eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
            return false;
        }

        case BdcKind::Ar: {
            const auto& d = cmd.ar;
            const uint32_t r_bits = tiu_prec_bits(d.opt_res0_prec);
            const uint32_t a_bits = tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t b_bits = tiu_prec_bits(d.opt_opd1_prec);
            const uint32_t c_bits = tiu_prec_bits(d.opt_opd2_prec);
            const auto s_r = resolve_tiu_strides(d.short_res0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 r_bits, d.res0_addr,
                                                 d.res0_n_str, d.res0_c_str, d.res0_h_str, d.res0_w_str);
            const auto s_a = resolve_tiu_strides(d.short_opd0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 a_bits, d.opd0_addr,
                                                 d.opd0_n_str, d.opd0_c_str, d.opd0_h_str, d.opd0_w_str);
            const auto s_b = resolve_tiu_strides(d.short_opd1_str, d.res0_c, d.res0_h, d.res0_w,
                                                 b_bits, d.opd1_addr,
                                                 d.opd1_n_str, d.opd1_c_str, d.opd1_h_str, d.opd1_w_str);
            const auto s_c = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 c_bits, d.opd2_addr, 0, 0, 0, 0);

            const size_t total = static_cast<size_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            std::vector<uint32_t> out_vals(total);
            size_t idx = 0;

            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t raw0 = d.opd0_addr;
                            if (!d.opt_opd0_const) {
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                         a_bits, raw0, err)) {
                                    return false;
                                }
                            }
                            uint32_t raw1 = d.opd1_addr;
                            if (d.tsk_opd_num >= 2 && !d.opt_opd1_const) {
                                if (!lmem.read_elem_bits(d.opd1_addr, c,
                                                         lmem_elem_offset(d.opd1_addr, n, c, h, w, s_b),
                                                         b_bits, raw1, err)) {
                                    return false;
                                }
                            }
                            uint32_t raw2 = d.opd2_addr;
                            if (d.tsk_opd_num >= 3 && !d.opt_opd2_const) {
                                if (!lmem.read_elem_bits(d.opd2_addr, c,
                                                         lmem_elem_offset(d.opd2_addr, n, c, h, w, s_c),
                                                         c_bits, raw2, err)) {
                                    return false;
                                }
                            }

                            uint32_t res_raw = 0u;
                            const bool flt_mode = is_float_prec(d.opt_res0_prec) || is_float_prec(d.opt_opd0_prec);
                            switch (d.tsk_eu_typ) {
                                case ArEuType::Copy:
                                    res_raw = raw0;
                                    break;
                                case ArEuType::Cast: {
                                    if (is_float_prec(d.opt_opd0_prec) || is_float_prec(d.opt_res0_prec)) {
                                        float fv = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        res_raw = float_to_raw(fv, d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t iv = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        res_raw = int64_to_raw(iv, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Add:
                                case ArEuType::AddSatu: {
                                    if (flt_mode) {
                                        float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = float_to_raw(a + b, d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = int64_to_raw(a + b, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Sub:
                                case ArEuType::SubSatu: {
                                    if (flt_mode) {
                                        float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = float_to_raw(a - b, d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = int64_to_raw(a - b, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Mul:
                                case ArEuType::MulSatu:
                                case ArEuType::FuseMulCast: {
                                    if (flt_mode) {
                                        float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = float_to_raw(a * b, d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = int64_to_raw(a * b, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Div: {
                                    if (flt_mode) {
                                        float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = float_to_raw(a / b, d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = int64_to_raw(b != 0 ? (a / b) : 0, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Max: {
                                    if (flt_mode) {
                                        float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = float_to_raw(std::max(a, b), d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = int64_to_raw(std::max(a, b), d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Min: {
                                    if (flt_mode) {
                                        float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = float_to_raw(std::min(a, b), d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t b = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        res_raw = int64_to_raw(std::min(a, b), d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Clamp: {
                                    if (flt_mode) {
                                        float x = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        float lo = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        float hi = raw_to_float(raw2, d.opt_opd2_prec, d.opt_opd2_sign);
                                        res_raw = float_to_raw(std::min(std::max(x, lo), hi),
                                                               d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t x = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        int64_t lo = raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                        int64_t hi = raw_to_int64(raw2, d.opt_opd2_prec, d.opt_opd2_sign);
                                        res_raw = int64_to_raw(std::min(std::max(x, lo), hi), d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::Mac: {
                                    uint32_t cur_raw = 0u;
                                    if (!lmem.read_elem_bits(d.res0_addr, c,
                                                             lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                             r_bits, cur_raw, err)) {
                                        return false;
                                    }
                                    float cur = raw_to_float(cur_raw, d.opt_res0_prec, d.opt_res0_sign);
                                    float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                    float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                    // Match CV84X6 sAR MAC rounding: product rounded to FP32 before accumulate
                                    float prod = a * b;
                                    res_raw = float_to_raw(cur + prod, d.opt_res0_prec, d.opt_res0_sign);
                                    break;
                                }
                                case ArEuType::Abs: {
                                    if (flt_mode) {
                                        float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        res_raw = float_to_raw(std::fabs(a), d.opt_res0_prec, d.opt_res0_sign);
                                    } else {
                                        int64_t a = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                        res_raw = int64_to_raw(a < 0 ? -a : a, d.opt_res0_prec);
                                    }
                                    break;
                                }
                                case ArEuType::FsubAbs: {
                                    float a = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                    float b = raw_to_float(raw1, d.opt_opd1_prec, d.opt_opd1_sign);
                                    res_raw = float_to_raw(std::fabs(a - b), d.opt_res0_prec, d.opt_res0_sign);
                                    break;
                                }
                                case ArEuType::And:
                                    res_raw = raw0 & raw1;
                                    break;
                                case ArEuType::Or:
                                    res_raw = raw0 | raw1;
                                    break;
                                case ArEuType::Xor:
                                    res_raw = raw0 ^ raw1;
                                    break;
                                case ArEuType::Not:
                                    res_raw = ~raw0;
                                    break;
                                case ArEuType::LogicShift: {
                                    int32_t sh = static_cast<int32_t>(raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign));
                                    const uint32_t width_mask = (r_bits == 32u) ? 0xFFFFFFFFu : ((1u << r_bits) - 1u);
                                    uint32_t u = raw0 & width_mask;
                                    if (sh >= 0) {
                                        res_raw = (sh >= 32) ? 0u : ((u << sh) & width_mask);
                                    } else {
                                        int32_t rsh = -sh;
                                        res_raw = (rsh >= 32) ? 0u : (u >> rsh);
                                    }
                                    break;
                                }
                                case ArEuType::ArithShift: {
                                    int32_t sh = static_cast<int32_t>(raw_to_int64(raw1, d.opt_opd1_prec, d.opt_opd1_sign));
                                    int64_t sv = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                    if (sh >= 0) {
                                        res_raw = int64_to_raw(sh >= 32 ? 0 : (sv << sh), d.opt_res0_prec);
                                    } else {
                                        int32_t rsh = -sh;
                                        res_raw = int64_to_raw(rsh >= 32 ? (sv < 0 ? -1 : 0) : (sv >> rsh), d.opt_res0_prec);
                                    }
                                    break;
                                }
                                default:
                                    err = "Unsupported Ar eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                                    return false;
                            }
                            out_vals[idx++] = res_raw;
                        }
                    }
                }
            }

            idx = 0;
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            if (!lmem.write_elem_bits(d.res0_addr, c,
                                                      lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                      r_bits, out_vals[idx++], err)) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }

        case BdcKind::Sfu: {
            const auto& d = cmd.sfu;
            const uint32_t a_bits = tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t r_bits = tiu_prec_bits(d.opt_res0_prec);
            const auto s_a = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 a_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 r_bits, d.res0_addr, 0, 0, 0, 0);
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t raw0 = 0u;
                            if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                     lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                     a_bits, raw0, err)) {
                                return false;
                            }
                            float x = raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                            float y = 0.0f;
                            if (d.tsk_eu_typ == SfuEuType::Rsqrt) {
                                y = 1.0f / std::sqrt(x);
                            } else {
                                err = "Unsupported Sfu eu_type=" + std::to_string(static_cast<int>(d.tsk_eu_typ));
                                return false;
                            }
                            uint32_t out_raw = float_to_raw(y, d.opt_res0_prec, d.opt_res0_sign);
                            if (!lmem.write_elem_bits(d.res0_addr, c,
                                                      lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                      r_bits, out_raw, err)) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }

        case BdcKind::Reduce: {
            const auto& d = cmd.reduce;
            const uint32_t a_bits = tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t r_bits = tiu_prec_bits(d.opt_res0_prec);
            const auto s_a = resolve_tiu_strides(d.short_opd0_str, d.opd0_c, d.opd0_h, d.opd0_w,
                                                 a_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(d.short_res0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 r_bits, d.res0_addr, 0, 0, 0, 0);
            const bool flt_mode = is_float_prec(d.opt_opd0_prec) || is_float_prec(d.opt_res0_prec);
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    if (flt_mode) {
                        double acc = 0.0;
                        if (d.tsk_eu_typ == ReduceEuType::Max) acc = -std::numeric_limits<double>::infinity();
                        else if (d.tsk_eu_typ == ReduceEuType::AbsMax) acc = 0.0;
                        else if (d.tsk_eu_typ == ReduceEuType::Min) acc = std::numeric_limits<double>::infinity();
                        for (uint32_t h = 0; h < d.opd0_h; ++h) {
                            for (uint32_t w = 0; w < d.opd0_w; ++w) {
                                uint32_t raw0 = 0u;
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                         a_bits, raw0, err)) {
                                    return false;
                                }
                                double v = static_cast<double>(raw_to_float(raw0, d.opt_opd0_prec, d.opt_opd0_sign));
                                switch (d.tsk_eu_typ) {
                                    case ReduceEuType::Max:      if (v > acc) acc = v; break;
                                    case ReduceEuType::AbsMax:   if (std::fabs(v) > acc) acc = std::fabs(v); break;
                                    case ReduceEuType::Min:      if (v < acc) acc = v; break;
                                    case ReduceEuType::Sum:      acc += v; break;
                                    case ReduceEuType::PowerSum: acc += v * v; break;
                                }
                            }
                        }
                        float out_f = static_cast<float>(acc);
                        if (d.opt_relu && out_f < 0.0f) out_f = 0.0f;
                        uint32_t out_raw = float_to_raw(out_f, d.opt_res0_prec, d.opt_res0_sign);
                        if (!lmem.write_elem_bits(d.res0_addr, c,
                                                  lmem_elem_offset(d.res0_addr, n, c, 0, 0, s_r),
                                                  r_bits, out_raw, err)) {
                            return false;
                        }
                    } else {
                        int64_t acc = 0;
                        if (d.tsk_eu_typ == ReduceEuType::Max) acc = INT64_MIN;
                        else if (d.tsk_eu_typ == ReduceEuType::Min) acc = INT64_MAX;
                        for (uint32_t h = 0; h < d.opd0_h; ++h) {
                            for (uint32_t w = 0; w < d.opd0_w; ++w) {
                                uint32_t raw0 = 0u;
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_a),
                                                         a_bits, raw0, err)) {
                                    return false;
                                }
                                int64_t v = raw_to_int64(raw0, d.opt_opd0_prec, d.opt_opd0_sign);
                                switch (d.tsk_eu_typ) {
                                    case ReduceEuType::Max:      if (v > acc) acc = v; break;
                                    case ReduceEuType::AbsMax:   if (std::abs(v) > acc) acc = std::abs(v); break;
                                    case ReduceEuType::Min:      if (v < acc) acc = v; break;
                                    case ReduceEuType::Sum:      acc += v; break;
                                    case ReduceEuType::PowerSum: acc += v * v; break;
                                }
                            }
                        }
                        if (d.opt_relu && acc < 0) acc = 0;
                        uint32_t out_raw = int64_to_raw(acc, d.opt_res0_prec);
                        if (!lmem.write_elem_bits(d.res0_addr, c,
                                                  lmem_elem_offset(d.res0_addr, n, c, 0, 0, s_r),
                                                  r_bits, out_raw, err)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        case BdcKind::Cmp: {
            const auto& d = cmd.cmp;
            const uint32_t cmp_bits = tiu_prec_bits(d.opt_opd0_prec);
            const uint32_t sel_bits = tiu_prec_bits(d.opt_opd2_prec);
            const auto s_0 = resolve_tiu_strides(d.short_opd0_str, d.res0_c, d.res0_h, d.res0_w,
                                                 cmp_bits, d.opd0_addr, 0, 0, 0, 0);
            const auto s_1 = resolve_tiu_strides(d.short_opd1_str, d.res0_c, d.res0_h, d.res0_w,
                                                 cmp_bits, d.opd1_addr,
                                                 d.opd1_n_str, d.opd1_c_str, d.opd1_h_str, d.opd1_w_str);
            const auto s_2 = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 sel_bits, d.opd2_addr, 0, 0, 0, 0);
            const auto s_3 = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 sel_bits, d.opd3_addr, 0, 0, 0, 0);
            const auto s_r = resolve_tiu_strides(ShortStride::AlignEu, d.res0_c, d.res0_h, d.res0_w,
                                                 sel_bits, d.res0_addr, 0, 0, 0, 0);

            const size_t total = static_cast<size_t>(d.res0_n) * d.res0_c * d.res0_h * d.res0_w;
            std::vector<uint32_t> out_vals(total);
            size_t idx = 0;

            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            uint32_t r0 = d.opd0_addr;
                            if (!d.opt_opd0_const) {
                                if (!lmem.read_elem_bits(d.opd0_addr, c,
                                                         lmem_elem_offset(d.opd0_addr, n, c, h, w, s_0),
                                                         cmp_bits, r0, err)) {
                                    return false;
                                }
                            }
                            uint32_t r1 = d.opd1_addr;
                            if (!d.opt_opd1_const) {
                                if (!lmem.read_elem_bits(d.opd1_addr, c,
                                                         lmem_elem_offset(d.opd1_addr, n, c, h, w, s_1),
                                                         cmp_bits, r1, err)) {
                                    return false;
                                }
                            }
                            uint32_t r2 = d.opd2_addr;
                            if (!d.opt_opd2_const) {
                                if (!lmem.read_elem_bits(d.opd2_addr, c,
                                                         lmem_elem_offset(d.opd2_addr, n, c, h, w, s_2),
                                                         sel_bits, r2, err)) {
                                    return false;
                                }
                            }
                            uint32_t r3 = d.opd3_addr;
                            if (!d.opt_opd3_const) {
                                if (!lmem.read_elem_bits(d.opd3_addr, c,
                                                         lmem_elem_offset(d.opd3_addr, n, c, h, w, s_3),
                                                         sel_bits, r3, err)) {
                                    return false;
                                }
                            }
                            bool cond = false;
                            if (is_float_prec(d.opt_opd0_prec)) {
                                float a = raw_to_float(r0, d.opt_opd0_prec, d.opt_opd0_sign);
                                float b = raw_to_float(r1, d.opt_opd0_prec, d.opt_opd0_sign);
                                switch (d.tsk_eu_typ) {
                                    case CmpEuType::Se:      cond = (a == b); break;
                                    case CmpEuType::Sg:
                                    case CmpEuType::GtAndSg: cond = (a > b); break;
                                    case CmpEuType::Sl:
                                    case CmpEuType::LtAndSl: cond = (a < b); break;
                                }
                            } else {
                                int64_t a = raw_to_int64(r0, d.opt_opd0_prec, d.opt_opd0_sign);
                                int64_t b = raw_to_int64(r1, d.opt_opd0_prec, d.opt_opd0_sign);
                                switch (d.tsk_eu_typ) {
                                    case CmpEuType::Se:      cond = (a == b); break;
                                    case CmpEuType::Sg:
                                    case CmpEuType::GtAndSg: cond = (a > b); break;
                                    case CmpEuType::Sl:
                                    case CmpEuType::LtAndSl: cond = (a < b); break;
                                }
                            }
                            out_vals[idx++] = cond ? r2 : r3;
                        }
                    }
                }
            }

            idx = 0;
            for (uint32_t n = 0; n < d.res0_n; ++n) {
                for (uint32_t c = 0; c < d.res0_c; ++c) {
                    for (uint32_t h = 0; h < d.res0_h; ++h) {
                        for (uint32_t w = 0; w < d.res0_w; ++w) {
                            if (!lmem.write_elem_bits(d.res0_addr, c,
                                                      lmem_elem_offset(d.res0_addr, n, c, h, w, s_r),
                                                      sel_bits, out_vals[idx++], err)) {
                                return false;
                            }
                        }
                    }
                }
            }
            return true;
        }

        default:
            err = "Unknown BDC kind";
            return false;
    }
}

} // namespace

uint8_t* IsaEmulator::alloc_region(uint8_t tag, size_t size_bytes, bool writable, bool poison_nan) {
    const size_t alloc_sz = align_up_sz(std::max<size_t>(size_bytes, 256u), 256u);
    EmuRegion reg;
    reg.tag = tag;
    reg.writable = writable;
    reg.data.resize(alloc_sz, 0);
    if (poison_nan) {
        fill_nan_poison(reg.data.data(), reg.data.size());
    }
    aliases_.erase(tag);
    regions_[tag] = std::move(reg);
    return regions_[tag].data.data();
}

void IsaEmulator::bind_alias_region(uint8_t alias_tag, uint8_t backing_tag,
                                    uint64_t byte_offset, size_t size_bytes, bool writable) {
    AliasBinding a;
    a.backing_tag = backing_tag;
    a.base_offset = byte_offset;
    a.size = size_bytes;
    a.writable = writable;
    regions_.erase(alias_tag);
    aliases_[alias_tag] = a;
}

void IsaEmulator::clear_regions() {
    regions_.clear();
    aliases_.clear();
}

uint8_t* IsaEmulator::region_data(uint8_t tag) {
    auto it = regions_.find(tag);
    if (it != regions_.end()) return it->second.data.data();
    auto ait = aliases_.find(tag);
    if (ait != aliases_.end()) {
        auto bit = regions_.find(ait->second.backing_tag);
        if (bit != regions_.end()) return bit->second.data.data() + ait->second.base_offset;
    }
    return nullptr;
}

const uint8_t* IsaEmulator::region_data(uint8_t tag) const {
    auto it = regions_.find(tag);
    if (it != regions_.end()) return it->second.data.data();
    auto ait = aliases_.find(tag);
    if (ait != aliases_.end()) {
        auto bit = regions_.find(ait->second.backing_tag);
        if (bit != regions_.end()) return bit->second.data.data() + ait->second.base_offset;
    }
    return nullptr;
}

size_t IsaEmulator::region_size(uint8_t tag) const {
    auto it = regions_.find(tag);
    if (it != regions_.end()) return it->second.data.size();
    auto ait = aliases_.find(tag);
    if (ait != aliases_.end()) return ait->second.size;
    return 0;
}

void IsaEmulator::write_region(uint8_t tag, uint64_t byte_offset, const void* src, size_t bytes) {
    uint8_t* ptr = nullptr;
    std::string err;
    if (!resolve_ddr(tag, byte_offset, bytes, /*is_write=*/false, ptr, err)) {
        throw std::out_of_range("IsaEmulator::write_region: " + err);
    }
    if (bytes > 0) std::memcpy(ptr, src, bytes);
}

void IsaEmulator::read_region(uint8_t tag, uint64_t byte_offset, void* dst, size_t bytes) const {
    const uint8_t* base = region_data(tag);
    const size_t cap = region_size(tag);
    if (!base || byte_offset + bytes > cap) {
        throw std::out_of_range("IsaEmulator::read_region OOB for tag=" + std::to_string(tag));
    }
    if (bytes > 0) std::memcpy(dst, base + byte_offset, bytes);
}

bool IsaEmulator::resolve_ddr(uint8_t tag, uint64_t offset, size_t bytes, bool is_write,
                              uint8_t*& out_ptr, std::string& err) {
    auto it = regions_.find(tag);
    if (it != regions_.end()) {
        if (is_write && !it->second.writable) {
            err = "DDR write to read-only tag=" + std::to_string(tag);
            return false;
        }
        if (offset > it->second.data.size() || bytes > it->second.data.size() - offset) {
            std::ostringstream oss;
            oss << "DDR OOB " << (is_write ? "write" : "read")
                << " tag=" << static_cast<int>(tag)
                << " off=" << offset << " len=" << bytes
                << " cap=" << it->second.data.size();
            err = oss.str();
            return false;
        }
        out_ptr = it->second.data.data() + offset;
        return true;
    }
    auto ait = aliases_.find(tag);
    if (ait != aliases_.end()) {
        if (is_write && !ait->second.writable) {
            err = "DDR write to read-only alias tag=" + std::to_string(tag);
            return false;
        }
        if (offset > ait->second.size || bytes > ait->second.size - offset) {
            std::ostringstream oss;
            oss << "DDR alias OOB " << (is_write ? "write" : "read")
                << " alias_tag=" << static_cast<int>(tag)
                << " off=" << offset << " len=" << bytes
                << " cap=" << ait->second.size;
            err = oss.str();
            return false;
        }
        return resolve_ddr(ait->second.backing_tag, ait->second.base_offset + offset,
                           bytes, is_write, out_ptr, err);
    }
    err = "DDR access to unmapped tag=" + std::to_string(tag);
    return false;
}

bool IsaEmulator::exec_gdma_op_impl(const DecodedGdma& cmd, void* lmem_ptr,
                                    std::vector<uint8_t>* l2_sram, EmuStats& stats,
                                    std::string& err) {
    auto& lmem = *static_cast<CoreLmem*>(lmem_ptr);
    if (cmd.kind == GdmaKind::Sys) return true;

    if (cmd.kind == GdmaKind::General) {
        if (!l2_sram) {
            err = "DMA_general requires L2 SRAM context (use execute_dual_rank_c2c)";
            return false;
        }
        const auto& d = cmd.general;
        const size_t elem_b = dma_format_bits(d.src_data_format) / 8u;
        if (elem_b == 0u) {
            err = "Unsupported sub-byte DMA format in General";
            return false;
        }
        const size_t total_elems = static_cast<size_t>(d.src_nsize) * d.src_csize * d.src_hsize * d.src_wsize;
        const size_t n_bytes = total_elems * elem_b;
        auto resolve_gen = [&](uint64_t addr45, bool is_write, uint8_t*& out) -> bool {
            const uint8_t tag = extract_tag(addr45);
            if (tag == 0u) {
                if (addr45 < kL2SramBaseAddr || (addr45 - kL2SramBaseAddr) + n_bytes > l2_sram->size()) {
                    err = "DMA_general L2 SRAM OOB";
                    return false;
                }
                out = l2_sram->data() + static_cast<size_t>(addr45 - kL2SramBaseAddr);
                return true;
            }
            return resolve_ddr(tag, extract_offset(addr45), n_bytes, is_write, out, err);
        };
        uint8_t* sp = nullptr;
        uint8_t* dp = nullptr;
        if (!resolve_gen(d.src_addr, false, sp) || !resolve_gen(d.dst_addr, true, dp)) {
            return false;
        }
        std::memcpy(dp, sp, n_bytes);
        stats.dma_bytes_read += n_bytes;
        stats.dma_bytes_written += n_bytes;
        return true;
    }

    if (cmd.kind == GdmaKind::Tensor || cmd.kind == GdmaKind::Matrix) {
        const bool is_mat = (cmd.kind == GdmaKind::Matrix);
        const DmaFormat fmt = is_mat ? cmd.matrix.src_data_format : cmd.tensor.src_data_format;
        const uint8_t fill_en = is_mat ? cmd.matrix.fill_constant_en : cmd.tensor.fill_constant_en;
        const uint32_t fill_val = is_mat ? cmd.matrix.constant_value : cmd.tensor.constant_value;
        const uint8_t stride_en = is_mat ? cmd.matrix.stride_enable : cmd.tensor.stride_enable;
        const uint64_t src_addr = is_mat ? cmd.matrix.src_addr : cmd.tensor.src_addr;
        const uint64_t dst_addr = is_mat ? cmd.matrix.dst_addr : cmd.tensor.dst_addr;
        const uint16_t sn = is_mat ? cmd.matrix.src_nsize : cmd.tensor.src_nsize;
        const uint16_t sc = is_mat ? cmd.matrix.src_csize : cmd.tensor.src_csize;
        const uint16_t sh = is_mat ? cmd.matrix.src_hsize : cmd.tensor.src_hsize;
        const uint16_t sw = is_mat ? cmd.matrix.src_wsize : cmd.tensor.src_wsize;
        const uint16_t dn = is_mat ? cmd.matrix.dst_nsize : cmd.tensor.dst_nsize;
        const uint16_t dc = is_mat ? cmd.matrix.dst_csize : cmd.tensor.dst_csize;
        const uint16_t dh = is_mat ? cmd.matrix.dst_hsize : cmd.tensor.dst_hsize;
        const uint16_t dw = is_mat ? cmd.matrix.dst_wsize : cmd.tensor.dst_wsize;

        uint32_t s_ns = is_mat ? cmd.matrix.src_nstride : cmd.tensor.src_nstride;
        uint32_t s_cs = is_mat ? cmd.matrix.src_cstride : cmd.tensor.src_cstride;
        uint32_t s_hs = is_mat ? cmd.matrix.src_hstride : cmd.tensor.src_hstride;
        uint32_t s_ws = is_mat ? cmd.matrix.src_wstride : cmd.tensor.src_wstride;
        uint32_t d_ns = is_mat ? cmd.matrix.dst_nstride : cmd.tensor.dst_nstride;
        uint32_t d_cs = is_mat ? cmd.matrix.dst_cstride : cmd.tensor.dst_cstride;
        uint32_t d_hs = is_mat ? cmd.matrix.dst_hstride : cmd.tensor.dst_hstride;
        uint32_t d_ws = is_mat ? cmd.matrix.dst_wstride : cmd.tensor.dst_wstride;

        const uint32_t bits = dma_format_bits(fmt);
        const size_t elem_b = bits / 8u;
        if (elem_b == 0) {
            err = "Unsupported sub-byte DMA format in Tensor/Matrix";
            return false;
        }
        const uint8_t src_tag = extract_tag(src_addr);
        const uint64_t src_off = extract_offset(src_addr);
        const uint8_t dst_tag = extract_tag(dst_addr);
        const uint64_t dst_off = extract_offset(dst_addr);

        if (!stride_en) {
            s_ws = 1; s_hs = sw; s_cs = static_cast<uint32_t>(sh) * sw;
            s_ns = (src_tag == kTagLocalMem) ? (div_up(sc, kNpuNum) * s_cs) : (sc * s_cs);
            d_ws = 1; d_hs = dw; d_cs = static_cast<uint32_t>(dh) * dw;
            d_ns = (dst_tag == kTagLocalMem) ? (div_up(dc, kNpuNum) * d_cs) : (dc * d_cs);
        }

        const size_t src_total = static_cast<size_t>(sn) * sc * sh * sw;
        const size_t dst_total = static_cast<size_t>(dn) * dc * dh * dw;
        if (!fill_en && src_total != dst_total) {
            std::ostringstream oss;
            oss << "DMA element count mismatch: src=" << src_total << " dst=" << dst_total;
            err = oss.str();
            return false;
        }

        std::vector<uint8_t> staging(dst_total * elem_b);
        if (fill_en) {
            for (size_t i = 0; i < dst_total; ++i) {
                std::memcpy(staging.data() + i * elem_b, &fill_val, elem_b);
            }
        } else {
            size_t flat = 0;
            const uint32_t s_start_lane = (src_tag == kTagLocalMem) ? static_cast<uint32_t>(src_off / kLaneSize) : 0u;
            const uint64_t s_lane_off = (src_tag == kTagLocalMem) ? (src_off % kLaneSize) : src_off;
            for (uint32_t n = 0; n < sn; ++n) {
                for (uint32_t c = 0; c < sc; ++c) {
                    for (uint32_t h = 0; h < sh; ++h) {
                        if (s_ws == 1u) {
                            uint8_t* sp = nullptr;
                            const size_t row_bytes = static_cast<size_t>(sw) * elem_b;
                            if (src_tag == kTagLocalMem) {
                                const uint32_t lane = (s_start_lane + c) % kNpuNum;
                                const uint64_t c_blk = (s_start_lane + c) / kNpuNum;
                                const uint64_t eoff = static_cast<uint64_t>(n) * s_ns +
                                                      c_blk * s_cs +
                                                      static_cast<uint64_t>(h) * s_hs;
                                if (!lmem.access(lane, s_lane_off + eoff * elem_b, row_bytes, sp, err)) {
                                    return false;
                                }
                            } else {
                                const uint64_t eoff = static_cast<uint64_t>(n) * s_ns +
                                                      static_cast<uint64_t>(c) * s_cs +
                                                      static_cast<uint64_t>(h) * s_hs;
                                if (!resolve_ddr(src_tag, src_off + eoff * elem_b, row_bytes, false, sp, err)) {
                                    return false;
                                }
                            }
                            std::memcpy(staging.data() + flat * elem_b, sp, row_bytes);
                            flat += sw;
                        } else {
                            for (uint32_t w = 0; w < sw; ++w) {
                                uint8_t* sp = nullptr;
                                if (src_tag == kTagLocalMem) {
                                    const uint32_t lane = (s_start_lane + c) % kNpuNum;
                                    const uint64_t c_blk = (s_start_lane + c) / kNpuNum;
                                    const uint64_t eoff = static_cast<uint64_t>(n) * s_ns +
                                                          c_blk * s_cs +
                                                          static_cast<uint64_t>(h) * s_hs +
                                                          static_cast<uint64_t>(w) * s_ws;
                                    if (!lmem.access(lane, s_lane_off + eoff * elem_b, elem_b, sp, err)) {
                                        return false;
                                    }
                                } else {
                                    const uint64_t eoff = static_cast<uint64_t>(n) * s_ns +
                                                          static_cast<uint64_t>(c) * s_cs +
                                                          static_cast<uint64_t>(h) * s_hs +
                                                          static_cast<uint64_t>(w) * s_ws;
                                    if (!resolve_ddr(src_tag, src_off + eoff * elem_b, elem_b, false, sp, err)) {
                                        return false;
                                    }
                                }
                                std::memcpy(staging.data() + flat * elem_b, sp, elem_b);
                                flat++;
                            }
                        }
                    }
                }
            }
            stats.dma_bytes_read += staging.size();
        }

        size_t flat = 0;
        const uint32_t d_start_lane = (dst_tag == kTagLocalMem) ? static_cast<uint32_t>(dst_off / kLaneSize) : 0u;
        const uint64_t d_lane_off = (dst_tag == kTagLocalMem) ? (dst_off % kLaneSize) : dst_off;
        for (uint32_t n = 0; n < dn; ++n) {
            for (uint32_t c = 0; c < dc; ++c) {
                for (uint32_t h = 0; h < dh; ++h) {
                    if (d_ws == 1u) {
                        uint8_t* dp = nullptr;
                        const size_t row_bytes = static_cast<size_t>(dw) * elem_b;
                        if (dst_tag == kTagLocalMem) {
                            const uint32_t lane = (d_start_lane + c) % kNpuNum;
                            const uint64_t c_blk = (d_start_lane + c) / kNpuNum;
                            const uint64_t eoff = static_cast<uint64_t>(n) * d_ns +
                                                  c_blk * d_cs +
                                                  static_cast<uint64_t>(h) * d_hs;
                            if (!lmem.access(lane, d_lane_off + eoff * elem_b, row_bytes, dp, err)) {
                                return false;
                            }
                        } else {
                            const uint64_t eoff = static_cast<uint64_t>(n) * d_ns +
                                                  static_cast<uint64_t>(c) * d_cs +
                                                  static_cast<uint64_t>(h) * d_hs;
                            if (!resolve_ddr(dst_tag, dst_off + eoff * elem_b, row_bytes, true, dp, err)) {
                                return false;
                            }
                        }
                        std::memcpy(dp, staging.data() + flat * elem_b, row_bytes);
                        flat += dw;
                    } else {
                        for (uint32_t w = 0; w < dw; ++w) {
                            uint8_t* dp = nullptr;
                            if (dst_tag == kTagLocalMem) {
                                const uint32_t lane = (d_start_lane + c) % kNpuNum;
                                const uint64_t c_blk = (d_start_lane + c) / kNpuNum;
                                const uint64_t eoff = static_cast<uint64_t>(n) * d_ns +
                                                      c_blk * d_cs +
                                                      static_cast<uint64_t>(h) * d_hs +
                                                      static_cast<uint64_t>(w) * d_ws;
                                if (!lmem.access(lane, d_lane_off + eoff * elem_b, elem_b, dp, err)) {
                                    return false;
                                }
                            } else {
                                const uint64_t eoff = static_cast<uint64_t>(n) * d_ns +
                                                      static_cast<uint64_t>(c) * d_cs +
                                                      static_cast<uint64_t>(h) * d_hs +
                                                      static_cast<uint64_t>(w) * d_ws;
                                if (!resolve_ddr(dst_tag, dst_off + eoff * elem_b, elem_b, true, dp, err)) {
                                    return false;
                                }
                            }
                            std::memcpy(dp, staging.data() + flat * elem_b, elem_b);
                            flat++;
                        }
                    }
                }
            }
        }
        stats.dma_bytes_written += staging.size();
        return true;
    }

    if (cmd.kind == GdmaKind::Gather) {
        const auto& d = cmd.gather;
        const size_t elem_b = dma_format_bits(d.src_data_format) / 8u;
        if (elem_b == 0) {
            err = "Unsupported sub-byte DMA format in Gather";
            return false;
        }
        const uint8_t src_tag = extract_tag(d.src_addr);
        const uint64_t src_off = extract_offset(d.src_addr);
        const uint8_t dst_tag = extract_tag(d.dst_addr);
        const uint64_t dst_off = extract_offset(d.dst_addr);
        const uint8_t idx_tag = extract_tag(d.index_addr);
        const uint64_t idx_off = extract_offset(d.index_addr);

        const uint32_t s_start_lane = (src_tag == kTagLocalMem) ? static_cast<uint32_t>(src_off / kLaneSize) : 0u;
        const uint64_t s_lane_off = (src_tag == kTagLocalMem) ? (src_off % kLaneSize) : src_off;
        const uint32_t d_start_lane = (dst_tag == kTagLocalMem) ? static_cast<uint32_t>(dst_off / kLaneSize) : 0u;
        const uint64_t d_lane_off = (dst_tag == kTagLocalMem) ? (dst_off % kLaneSize) : dst_off;
        const uint32_t i_start_lane = (idx_tag == kTagLocalMem) ? static_cast<uint32_t>(idx_off / kLaneSize) : 0u;
        const uint64_t i_lane_off = (idx_tag == kTagLocalMem) ? (idx_off % kLaneSize) : idx_off;

        const size_t row_bytes = static_cast<size_t>(d.dst_wsize) * elem_b;
        std::vector<uint8_t> row_buf(row_bytes);

        for (uint32_t c = 0; c < d.dst_csize; ++c) {
            const uint32_t ic = (d.index_csize == 1u) ? 0u : c;
            const uint32_t sc = (d.src_csize == 1u) ? 0u : c;
            for (uint32_t h = 0; h < d.dst_hsize; ++h) {
                const uint32_t ih = (d.index_hsize == 1u) ? 0u : h;
                uint8_t* ip = nullptr;
                if (idx_tag == kTagLocalMem) {
                    const uint32_t lane = (i_start_lane + ic) % kNpuNum;
                    const uint64_t c_blk = (i_start_lane + ic) / kNpuNum;
                    const uint64_t eoff = c_blk * d.index_cstride + ih;
                    if (!lmem.access(lane, i_lane_off + eoff * 4u, 4u, ip, err)) return false;
                } else {
                    const uint64_t eoff = static_cast<uint64_t>(ic) * d.index_cstride + ih;
                    if (!resolve_ddr(idx_tag, idx_off + eoff * 4u, 4u, false, ip, err)) return false;
                }
                uint32_t raw_idx = 0;
                std::memcpy(&raw_idx, ip, 4u);

                const bool oob_idx = (raw_idx < d.start_point) ||
                                     ((raw_idx - d.start_point) >= d.src_hsize);
                if (oob_idx) {
                    if (!d.fill_constant_en) {
                        std::ostringstream oss;
                        oss << "DMA Gather index OOB: idx=" << raw_idx
                            << " start_point=" << d.start_point
                            << " src_hsize=" << d.src_hsize;
                        err = oss.str();
                        return false;
                    }
                    for (uint32_t w = 0; w < d.dst_wsize; ++w) {
                        std::memcpy(row_buf.data() + w * elem_b, &d.constant_value, elem_b);
                    }
                } else {
                    const uint32_t sh = raw_idx - d.start_point;
                    uint8_t* sp = nullptr;
                    if (src_tag == kTagLocalMem) {
                        const uint32_t lane = (s_start_lane + sc) % kNpuNum;
                        const uint64_t c_blk = (s_start_lane + sc) / kNpuNum;
                        const uint64_t eoff = c_blk * d.src_cstride + static_cast<uint64_t>(sh) * d.src_hstride;
                        if (!lmem.access(lane, s_lane_off + eoff * elem_b, row_bytes, sp, err)) return false;
                    } else {
                        const uint64_t eoff = static_cast<uint64_t>(sc) * d.src_cstride +
                                              static_cast<uint64_t>(sh) * d.src_hstride;
                        if (!resolve_ddr(src_tag, src_off + eoff * elem_b, row_bytes, false, sp, err)) return false;
                    }
                    std::memcpy(row_buf.data(), sp, row_bytes);
                    stats.dma_bytes_read += row_bytes;
                }

                uint8_t* dp = nullptr;
                if (dst_tag == kTagLocalMem) {
                    const uint32_t lane = (d_start_lane + c) % kNpuNum;
                    const uint64_t c_blk = (d_start_lane + c) / kNpuNum;
                    const uint64_t eoff = c_blk * d.dst_cstride + static_cast<uint64_t>(h) * d.dst_hstride;
                    if (!lmem.access(lane, d_lane_off + eoff * elem_b, row_bytes, dp, err)) return false;
                } else {
                    const uint64_t eoff = static_cast<uint64_t>(c) * d.dst_cstride +
                                          static_cast<uint64_t>(h) * d.dst_hstride;
                    if (!resolve_ddr(dst_tag, dst_off + eoff * elem_b, row_bytes, true, dp, err)) return false;
                }
                std::memcpy(dp, row_buf.data(), row_bytes);
                stats.dma_bytes_written += row_bytes;
            }
        }
        return true;
    }

    err = "Unknown GDMA kind";
    return false;
}

EmuResult IsaEmulator::execute(const MultiCoreCmdBuffer& cmd_buf, bool poison_lmem) {
    EmuResult res;
    const CoreTopology topo = cmd_buf.topology();
    if (!topo.valid()) {
        res.error = "Invalid CoreTopology";
        return res;
    }

    // Decode all streams first
    std::array<std::vector<DecodedBdc>, kCoreNum> bdc_streams;
    std::array<std::vector<DecodedGdma>, kCoreNum> gdma_streams;
    for (uint32_t c = 0; c < topo.num_cores; ++c) {
        std::string derr;
        if (!decode_bdc_stream(cmd_buf.core(c).bdc_data(), cmd_buf.core(c).bdc_size(),
                               bdc_streams[c], &derr)) {
            res.error = "Core" + std::to_string(c) + " BDC decode: " + derr;
            return res;
        }
        if (!decode_gdma_stream(cmd_buf.core(c).gdma_data(), cmd_buf.core(c).gdma_size(),
                                gdma_streams[c], &derr)) {
            res.error = "Core" + std::to_string(c) + " GDMA decode: " + derr;
            return res;
        }
    }

    // Allocate & NaN-poison per-core 16-lane x 256 KiB virtual LMEM
    std::array<CoreLmem, kCoreNum> lmems;
    if (poison_lmem) {
        for (uint32_t c = 0; c < topo.num_cores; ++c) {
            lmems[c].poison();
        }
    }

    auto exec_gdma_op = [&](uint32_t core_idx, const DecodedGdma& cmd, std::string& err) -> bool {
        return exec_gdma_op_impl(cmd, &lmems[core_idx], nullptr, res.stats, err);
    };

    // Exact interlocked multi-core scheduler (2 * num_cores engines)
    std::array<size_t, kCoreNum> bdc_pc{};
    std::array<size_t, kCoreNum> gdma_pc{};
    std::array<uint32_t, 512> total_sends{};
    std::array<std::array<uint32_t, 512>, kCoreNum * 2u> wait_round{};

    while (true) {
        bool progressed = false;
        bool any_active = false;
        res.stats.scheduler_ticks++;

        for (uint32_t c = 0; c < topo.num_cores; ++c) {
            // Advance BDC engine on core c as far as dependencies permit
            while (bdc_pc[c] < bdc_streams[c].size()) {
                any_active = true;
                const auto& b = bdc_streams[c][bdc_pc[c]];
                const uint32_t req_gdma =
                    (b.kind == BdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                if (gdma_pc[c] < req_gdma) break;

                if (b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                    const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                    const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                    const uint32_t eng = c * 2u;
                    if (total_sends[mid] < (wait_round[eng][mid] + 1u) * cnt) break;
                    wait_round[eng][mid]++;
                } else if (b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                    const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                    total_sends[mid]++;
                    res.stats.msg_sync_barriers++;
                } else {
                    std::string err;
                    if (!exec_bdc_op(b, lmems[c], err)) {
                        res.error = "Core" + std::to_string(c) + " BDC#" +
                                    std::to_string(b.cmd_id) + " (tsk=" +
                                    std::to_string(b.tsk_typ) + "/" +
                                    std::to_string(b.tsk_eu_typ) + "): " + err;
                        return res;
                    }
                }
                bdc_pc[c]++;
                res.stats.bdc_executed++;
                progressed = true;
            }

            // Advance GDMA engine on core c as far as dependencies permit
            while (gdma_pc[c] < gdma_streams[c].size()) {
                any_active = true;
                const auto& g = gdma_streams[c][gdma_pc[c]];
                const uint32_t req_bdc =
                    (g.kind == GdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                if (bdc_pc[c] < req_bdc) break;

                if (g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                    const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                    const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                    const uint32_t eng = c * 2u + 1u;
                    if (total_sends[mid] < (wait_round[eng][mid] + 1u) * cnt) break;
                    wait_round[eng][mid]++;
                } else if (g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                    const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                    total_sends[mid]++;
                    res.stats.msg_sync_barriers++;
                } else {
                    std::string err;
                    if (!exec_gdma_op(c, g, err)) {
                        res.error = "Core" + std::to_string(c) + " GDMA#" +
                                    std::to_string(g.cmd_id) + " (type=" +
                                    std::to_string(g.cmd_type) + "): " + err;
                        return res;
                    }
                }
                gdma_pc[c]++;
                res.stats.gdma_executed++;
                progressed = true;
            }
        }

        if (!any_active) break;
        if (!progressed) {
            std::ostringstream oss;
            oss << "Emulator DEADLOCK:";
            for (uint32_t c = 0; c < topo.num_cores; ++c) {
                oss << " C" << c << "(bdc=" << bdc_pc[c] << "/" << bdc_streams[c].size()
                    << ",gdma=" << gdma_pc[c] << "/" << gdma_streams[c].size() << ")";
            }
            res.error = oss.str();
            return res;
        }
    }

    res.ok = true;
    return res;
}

EmuResult IsaEmulator::execute_groups(const std::vector<const MultiCoreCmdBuffer*>& groups,
                                      bool poison_lmem) {
    EmuResult total;
    total.ok = true;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (!groups[i]) continue;
        EmuResult r = execute(*groups[i], poison_lmem);
        total.stats.bdc_executed += r.stats.bdc_executed;
        total.stats.gdma_executed += r.stats.gdma_executed;
        total.stats.msg_sync_barriers += r.stats.msg_sync_barriers;
        total.stats.dma_bytes_read += r.stats.dma_bytes_read;
        total.stats.dma_bytes_written += r.stats.dma_bytes_written;
        total.stats.scheduler_ticks += r.stats.scheduler_ticks;
        if (!r.ok) {
            total.ok = false;
            total.error = "Group[" + std::to_string(i) + "]: " + r.error;
            return total;
        }
    }
    return total;
}

EmuResult IsaEmulator::execute_dual_rank_c2c(IsaEmulator& rank0,
                                             IsaEmulator& rank1,
                                             const MultiCoreCmdBuffer& cmd0,
                                             const MultiCoreCmdBuffer& cmd1,
                                             bool poison_lmem) {
    EmuResult res;
    if (cmd0.num_cores() != kCoreNum || cmd0.core_start() != 0u ||
        cmd1.num_cores() != kCoreNum || cmd1.core_start() != 0u) {
        res.error = "execute_dual_rank_c2c requires 4-core full-chip topology on both ranks";
        return res;
    }

    struct RankExec {
        IsaEmulator* emu = nullptr;
        std::array<std::vector<DecodedBdc>, kCoreNum> bdc;
        std::array<std::vector<DecodedGdma>, kCoreNum> gdma;
        std::vector<DecodedCdma> cdma;
        std::array<CoreLmem, kCoreNum> lmems;
        std::vector<uint8_t> l2_sram;
        std::array<size_t, kCoreNum> bdc_pc{};
        std::array<size_t, kCoreNum> gdma_pc{};
        size_t cdma_pc = 0;
        std::array<uint32_t, 512> total_sends{};
        std::array<std::array<uint32_t, 512>, kCoreNum * 2u + 1u> wait_round{};
    };

    std::array<RankExec, 2> ranks;
    ranks[0].emu = &rank0;
    ranks[1].emu = &rank1;
    const std::array<const MultiCoreCmdBuffer*, 2> cmds = {&cmd0, &cmd1};

    for (size_t r = 0; r < 2u; ++r) {
        ranks[r].l2_sram.assign(kL2SramSizeBytes, 0xCC);
        for (uint32_t c = 0; c < kCoreNum; ++c) {
            if (poison_lmem) ranks[r].lmems[c].poison();
            std::string derr;
            if (!decode_bdc_stream(cmds[r]->core(c).bdc_data(), cmds[r]->core(c).bdc_size(),
                                   ranks[r].bdc[c], &derr)) {
                res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) + " BDC decode: " + derr;
                return res;
            }
            if (!decode_gdma_stream(cmds[r]->core(c).gdma_data(), cmds[r]->core(c).gdma_size(),
                                    ranks[r].gdma[c], &derr)) {
                res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) + " GDMA decode: " + derr;
                return res;
            }
        }
        if (cmds[r]->has_cdma()) {
            std::string derr;
            if (!decode_cdma_stream(cmds[r]->cdma().data(), cmds[r]->cdma().size(),
                                    ranks[r].cdma, &derr)) {
                res.error = "Rank" + std::to_string(r) + " CDMA decode: " + derr;
                return res;
            }
        }
    }

    while (true) {
        bool progressed = false;
        bool any_active = false;
        res.stats.scheduler_ticks++;

        for (size_t r = 0; r < 2u; ++r) {
            auto& rk = ranks[r];
            for (uint32_t c = 0; c < kCoreNum; ++c) {
                while (rk.bdc_pc[c] < rk.bdc[c].size()) {
                    any_active = true;
                    const auto& b = rk.bdc[c][rk.bdc_pc[c]];
                    const uint32_t req_gdma =
                        (b.kind == BdcKind::Sys) ? b.dep_id : (b.dep_enable ? b.dep_id : 0u);
                    if (rk.gdma_pc[c] < req_gdma) break;

                    if (b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((b.sys.imm >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u;
                        if (rk.total_sends[mid] < (rk.wait_round[eng][mid] + 1u) * cnt) break;
                        rk.wait_round[eng][mid]++;
                    } else if (b.kind == BdcKind::Sys && b.sys.tsk_eu_typ == SysEuType::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(b.sys.imm & 0x1FFu);
                        rk.total_sends[mid]++;
                        res.stats.msg_sync_barriers++;
                    } else {
                        std::string err;
                        if (!exec_bdc_op(b, rk.lmems[c], err)) {
                            res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) +
                                        " BDC#" + std::to_string(b.cmd_id) + ": " + err;
                            return res;
                        }
                    }
                    rk.bdc_pc[c]++;
                    res.stats.bdc_executed++;
                    progressed = true;
                }

                while (rk.gdma_pc[c] < rk.gdma[c].size()) {
                    any_active = true;
                    const auto& g = rk.gdma[c][rk.gdma_pc[c]];
                    const uint32_t req_bdc =
                        (g.kind == GdmaKind::Sys) ? g.dep_id : (g.dep_enable ? g.dep_id : 0u);
                    if (rk.bdc_pc[c] < req_bdc) break;

                    if (g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::WaitMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        const uint32_t cnt = static_cast<uint32_t>((g.sys.constant_value >> 16) & 0x7Fu);
                        const uint32_t eng = c * 2u + 1u;
                        if (rk.total_sends[mid] < (rk.wait_round[eng][mid] + 1u) * cnt) break;
                        rk.wait_round[eng][mid]++;
                    } else if (g.kind == GdmaKind::Sys && g.sys.sp_func == DmaSysSpFunc::SendMsg) {
                        const uint16_t mid = static_cast<uint16_t>(g.sys.constant_value & 0x1FFu);
                        rk.total_sends[mid]++;
                        res.stats.msg_sync_barriers++;
                    } else {
                        std::string err;
                        if (!rk.emu->exec_gdma_op_impl(g, &rk.lmems[c], &rk.l2_sram, res.stats, err)) {
                            res.error = "Rank" + std::to_string(r) + " Core" + std::to_string(c) +
                                        " GDMA#" + std::to_string(g.cmd_id) + ": " + err;
                            return res;
                        }
                    }
                    rk.gdma_pc[c]++;
                    res.stats.gdma_executed++;
                    progressed = true;
                }
            }

            while (rk.cdma_pc < rk.cdma.size()) {
                any_active = true;
                const auto& cd = rk.cdma[rk.cdma_pc];
                if (cd.kind != CdmaKind::Sys) break;
                if (cd.sys.sp_func == CdmaSysSpFunc::TxWaitMsg) {
                    const uint16_t mid = cd.sys.msg_id;
                    const uint32_t cnt = cd.sys.msg_cnt;
                    const uint32_t eng = kCoreNum * 2u;
                    if (rk.total_sends[mid] < (rk.wait_round[eng][mid] + 1u) * cnt) break;
                    rk.wait_round[eng][mid]++;
                } else if (cd.sys.sp_func == CdmaSysSpFunc::TxSendMsg) {
                    rk.total_sends[cd.sys.msg_id]++;
                    res.stats.msg_sync_barriers++;
                }
                rk.cdma_pc++;
                progressed = true;
            }
        }

        // Paired cross-chip CDMA_send + CDMA_recv BF16 ADD rendezvous
        if (ranks[0].cdma_pc + 1u < ranks[0].cdma.size() &&
            ranks[1].cdma_pc + 1u < ranks[1].cdma.size() &&
            ranks[0].cdma[ranks[0].cdma_pc].kind == CdmaKind::Send &&
            ranks[0].cdma[ranks[0].cdma_pc + 1u].kind == CdmaKind::Recv &&
            ranks[1].cdma[ranks[1].cdma_pc].kind == CdmaKind::Send &&
            ranks[1].cdma[ranks[1].cdma_pc + 1u].kind == CdmaKind::Recv) {
            const auto& s0 = ranks[0].cdma[ranks[0].cdma_pc].send;
            const auto& r0 = ranks[0].cdma[ranks[0].cdma_pc + 1u].recv;
            const auto& s1 = ranks[1].cdma[ranks[1].cdma_pc].send;
            const auto& r1 = ranks[1].cdma[ranks[1].cdma_pc + 1u].recv;
            const bool is_add = (r0.reduce_op == CdmaReduceOp::Add && r1.reduce_op == CdmaReduceOp::Add);
            const bool is_nop = (r0.reduce_op == CdmaReduceOp::Nop && r1.reduce_op == CdmaReduceOp::Nop);
            if (s0.n_elems != r1.n_elems || s1.n_elems != r0.n_elems ||
                s0.src_data_format != DmaFormat::Bf16 || r0.dst_data_format != DmaFormat::Bf16 ||
                (!is_add && !is_nop)) {
                res.error = "CDMA Send/Recv mismatch during dual-rank rendezvous";
                return res;
            }
            const size_t n = s0.n_elems;
            const size_t nb = n * sizeof(uint16_t);
            uint8_t* sp0 = nullptr;
            uint8_t* sp1 = nullptr;
            std::string err;
            if (!ranks[0].emu->resolve_ddr(extract_tag(s0.src_addr), extract_offset(s0.src_addr), nb, false, sp0, err) ||
                !ranks[1].emu->resolve_ddr(extract_tag(s1.src_addr), extract_offset(s1.src_addr), nb, false, sp1, err)) {
                res.error = "CDMA Send DDR OOB: " + err;
                return res;
            }
            if (r0.dst_addr < kL2SramBaseAddr || (r0.dst_addr - kL2SramBaseAddr) + nb > ranks[0].l2_sram.size() ||
                r1.dst_addr < kL2SramBaseAddr || (r1.dst_addr - kL2SramBaseAddr) + nb > ranks[1].l2_sram.size()) {
                res.error = "CDMA Recv L2 SRAM OOB";
                return res;
            }
            std::vector<uint16_t> tx0(n), tx1(n);
            std::memcpy(tx0.data(), sp0, nb);
            std::memcpy(tx1.data(), sp1, nb);
            auto* l2_0 = reinterpret_cast<uint16_t*>(ranks[0].l2_sram.data() + static_cast<size_t>(r0.dst_addr - kL2SramBaseAddr));
            auto* l2_1 = reinterpret_cast<uint16_t*>(ranks[1].l2_sram.data() + static_cast<size_t>(r1.dst_addr - kL2SramBaseAddr));
            if (is_nop) {
                std::memcpy(l2_0, tx1.data(), nb);
                std::memcpy(l2_1, tx0.data(), nb);
            } else {
                for (size_t i = 0; i < n; ++i) {
                    l2_0[i] = f32_to_bf16(bf16_to_f32(l2_0[i]) + bf16_to_f32(tx1[i]));
                    l2_1[i] = f32_to_bf16(bf16_to_f32(l2_1[i]) + bf16_to_f32(tx0[i]));
                }
            }
            ranks[0].cdma_pc += 2u;
            ranks[1].cdma_pc += 2u;
            progressed = true;
        }

        if (!any_active) break;
        if (!progressed) {
            res.error = "Dual-rank C2C emulator DEADLOCK";
            return res;
        }
    }

    res.ok = true;
    return res;
}

} // namespace cv84x6
