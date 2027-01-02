#include "tensor.hpp"
#include "buffer.hpp"
#include "device.hpp"
#include "cv84x6/jit_audio_encdec.hpp"

#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

float read_elem_as_f32(const uint8_t* ptr, ggml_type tp, size_t idx) {
    switch (tp) {
        case GGML_TYPE_F32: {
            float v = 0.0f;
            std::memcpy(&v, ptr + idx * 4u, 4u);
            return v;
        }
        case GGML_TYPE_F16: {
            uint16_t h = 0;
            std::memcpy(&h, ptr + idx * 2u, 2u);
            return f16_to_f32(h);
        }
        case GGML_TYPE_BF16: {
            uint16_t b = 0;
            std::memcpy(&b, ptr + idx * 2u, 2u);
            return bf16_to_f32(b);
        }
        default:
            throw std::invalid_argument("unsupported float input type");
    }
}

void write_elem_from_f32(uint8_t* ptr, ggml_type tp, size_t idx, float v) {
    switch (tp) {
        case GGML_TYPE_F32:
            std::memcpy(ptr + idx * 4u, &v, 4u);
            break;
        case GGML_TYPE_F16: {
            uint16_t h = f32_to_f16(v);
            std::memcpy(ptr + idx * 2u, &h, 2u);
            break;
        }
        case GGML_TYPE_BF16: {
            uint16_t b = f32_to_bf16(v);
            std::memcpy(ptr + idx * 2u, &b, 2u);
            break;
        }
        default:
            throw std::invalid_argument("unsupported float output type");
    }
}

namespace {

const ggml_tensor* root_base_of(const ggml_tensor* t, size_t* out_offs = nullptr) noexcept {
    size_t off = 0;
    int guard = 0;
    while (t && t->view_src && guard++ < 16) {
        off += t->view_offs;
        t = t->view_src;
    }
    if (out_offs) *out_offs = off;
    return t;
}

} // namespace

// Helper to materialize any tensor (including strided views) to a contiguous host buffer
std::vector<uint8_t> fetch_tensor_bytes(const ggml_tensor* t) {
    const ggml_tensor* base = root_base_of(t);
    size_t sz = ggml_nbytes(base);
    std::vector<uint8_t> buf(sz, 0);
    if (sz > 0 && !read_tensor_to_host(base, buf.data(), sz)) {
        throw std::runtime_error("unreadable fallback input");
    }
    return buf;
}

std::vector<float> fetch_tensor_as_f32_flat(const ggml_tensor* t) {
    size_t ne = static_cast<size_t>(ggml_nelements(t));
    std::vector<float> out(ne, 0.0f);
    if (ne == 0) return out;

    size_t view_off = 0;
    const ggml_tensor* base = root_base_of(t, &view_off);
    auto* bctx = (base->buffer && !ggml_backend_buffer_is_host(base->buffer))
                     ? find_buffer(base->buffer)
                     : nullptr;

    if (bctx && t->view_src == nullptr && ggml_is_contiguous(t) && is_repackable_weight(base)) {
        RepackedTensorInfo rmeta;
        bool has_repacked = false;
        {
            std::lock_guard<std::mutex> lk(bctx->mu);
            auto it = bctx->repacked_map.find(bctx->offset_of(base));
            if (it != bctx->repacked_map.end()) {
                rmeta = it->second;
                has_repacked = true;
            }
        }
        if (has_repacked) {
#ifndef CV84X6_ENABLE_BMLIB
            if (!rmeta.host_packed_exps.empty()) {
                std::vector<float> all;
                all.reserve(ne);
                for (const auto& hp : rmeta.host_packed_exps) {
                    auto slice = simulate_dq2_to_f32(hp);
                    all.insert(all.end(), slice.begin(), slice.end());
                }
                return all;
            }
#else
            if (bctx->dev_ctx->ensure_runtime()) {
                std::vector<float> all;
                all.reserve(ne);
                const size_t w_bytes =
                    static_cast<size_t>(rmeta.N) *
                    ((rmeta.weight_bits == 8u)
                         ? rmeta.K
                         : (rmeta.weight_bits == 5u
                                ? (rmeta.K / 2u + rmeta.K / 8u)
                                : (rmeta.weight_bits == 6u ? (rmeta.K / 2u + rmeta.K / 4u)
                                                           : (rmeta.K / 2u))));
                const size_t q_cnt = static_cast<size_t>(rmeta.N) * (rmeta.K / rmeta.group_size);
                for (uint32_t e = 0; e < rmeta.E; ++e) {
                    Dq2PackedWeight hp;
                    hp.N = rmeta.N;
                    hp.K = rmeta.K;
                    hp.group_size = rmeta.group_size;
                    hp.weight_bits = rmeta.weight_bits;
                    hp.weight_signed = false;
                    hp.sym_zp_bf16 = rmeta.sym_zp_bf16;
                    hp.weights.resize(w_bytes);
                    if (hp.has_sym_scale_2b()) hp.scale_bf16.resize(q_cnt);
                    else hp.scale_zp.resize(q_cnt);
                    if (rmeta.moe_sliced.enabled()) {
                        const auto& sl = rmeta.moe_sliced;
                        uint8_t* p0_dst = hp.weights.data();
                        uint8_t* p1_dst = hp.weights.data() + hp.plane1_byte_offset();
                        uint8_t* q_dst = hp.has_sym_scale_2b()
                                             ? reinterpret_cast<uint8_t*>(hp.scale_bf16.data())
                                             : reinterpret_cast<uint8_t*>(hp.scale_zp.data());
                        auto unpermute_lane_major = [&](uint8_t* dst_rows, const uint8_t* src_lm,
                                                        uint32_t slice_n, size_t row_b) {
                            const size_t n_per_lane = slice_n / kNpuNum;
                            for (uint32_t row = 0; row < slice_n; ++row) {
                                const size_t lane = row % kNpuNum;
                                const size_t s_idx = row / kNpuNum;
                                std::memcpy(dst_rows + static_cast<size_t>(row) * row_b,
                                            src_lm + (lane * n_per_lane + s_idx) * row_b, row_b);
                            }
                        };
                        std::vector<uint8_t> tmp_lm;
                        for (uint32_t s = 0; s < sl.n_slices; ++s) {
                            const size_t w0_off = static_cast<size_t>(sl.w0_base + static_cast<uint64_t>(s) * sl.w0_slice_stride +
                                                                      static_cast<uint64_t>(e) * sl.w0_exp_stride);
                            if (sl.lane_major) {
                                tmp_lm.resize(sl.w0_exp_stride);
                                bctx->ion.download(tmp_lm.data(), sl.w0_exp_stride, w0_off);
                                unpermute_lane_major(p0_dst + static_cast<size_t>(s) * sl.w0_exp_stride,
                                                     tmp_lm.data(), sl.slice_n, sl.p0_kb);
                            } else {
                                bctx->ion.download(p0_dst + static_cast<size_t>(s) * sl.w0_exp_stride,
                                                   sl.w0_exp_stride, w0_off);
                            }
                            if (sl.p1_kb > 0) {
                                const size_t w1_off = static_cast<size_t>(sl.w1_base + static_cast<uint64_t>(s) * sl.w1_slice_stride +
                                                                          static_cast<uint64_t>(e) * sl.w1_exp_stride);
                                if (sl.lane_major && (sl.p1_kb % kEuBytes) == 0) {
                                    tmp_lm.resize(sl.w1_exp_stride);
                                    bctx->ion.download(tmp_lm.data(), sl.w1_exp_stride, w1_off);
                                    unpermute_lane_major(p1_dst + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                         tmp_lm.data(), sl.slice_n, sl.p1_kb);
                                } else {
                                    bctx->ion.download(p1_dst + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                       sl.w1_exp_stride, w1_off);
                                }
                            }
                            const size_t q_off = static_cast<size_t>(sl.q_base + static_cast<uint64_t>(s) * sl.q_slice_stride +
                                                                     static_cast<uint64_t>(e) * sl.q_exp_stride);
                            if (sl.lane_major) {
                                tmp_lm.resize(sl.q_exp_stride);
                                bctx->ion.download(tmp_lm.data(), sl.q_exp_stride, q_off);
                                unpermute_lane_major(q_dst + static_cast<size_t>(s) * sl.q_exp_stride,
                                                     tmp_lm.data(), sl.slice_n,
                                                     static_cast<size_t>(sl.ng) * sl.q_elem_bytes);
                            } else {
                                bctx->ion.download(q_dst + static_cast<size_t>(s) * sl.q_exp_stride,
                                                   sl.q_exp_stride, q_off);
                            }
                        }
                    } else {
                        const uint64_t eo = static_cast<uint64_t>(e) * rmeta.expert_stride;
                        bctx->ion.download(hp.weights.data(), w_bytes, static_cast<size_t>(rmeta.w_offset + eo));
                        if (hp.has_sym_scale_2b()) {
                            bctx->ion.download(hp.scale_bf16.data(), q_cnt * sizeof(uint16_t),
                                               static_cast<size_t>(rmeta.q_offset + eo));
                        } else {
                            bctx->ion.download(hp.scale_zp.data(), q_cnt * sizeof(uint32_t),
                                               static_cast<size_t>(rmeta.q_offset + eo));
                        }
                    }
                    auto slice = simulate_dq2_to_f32(hp);
                    all.insert(all.end(), slice.begin(), slice.end());
                }
                return all;
            }
#endif
        }
    }

    auto raw = fetch_tensor_bytes(t);
    const uint8_t* ptr = raw.data() + view_off;

    if (ggml_is_contiguous(t)) {
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(out.data(), ptr, ne * sizeof(float));
            return out;
        }
        if (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16) {
            for (size_t i = 0; i < ne; ++i) out[i] = read_elem_as_f32(ptr, t->type, i);
            return out;
        }
        if (t->type == GGML_TYPE_Q5_0) {
            return dequantize_q5_0_to_f32(ptr, ne);
        }
        GgmlType gt{};
        if (map_ggml_quant_type(t->type, gt)) {
            return dequantize_raw_to_f32(ptr, ne, gt);
        }
        throw std::invalid_argument("unsupported fallback input type");
    }

    GgmlType gt{};
    if ((t->type == GGML_TYPE_Q5_0 || map_ggml_quant_type(t->type, gt)) &&
        t->nb[0] == ggml_type_size(t->type)) {
        const size_t row_ne = static_cast<size_t>(t->ne[0]);
        size_t out_off = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                    const uint8_t* rp = ptr + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1];
                    auto dq = (t->type == GGML_TYPE_Q5_0)
                                  ? dequantize_q5_0_to_f32(rp, row_ne)
                                  : dequantize_raw_to_f32(rp, row_ne, gt);
                    std::memcpy(out.data() + out_off, dq.data(), row_ne * sizeof(float));
                    out_off += row_ne;
                }
            }
        }
        return out;
    }

    size_t idx = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const uint8_t* p = ptr + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    out[idx++] = read_elem_as_f32(p, t->type, 0);
                }
            }
        }
    }
    return out;
}

std::vector<int64_t> fetch_tensor_i64_flat(const ggml_tensor* t) {
    const size_t ne = static_cast<size_t>(ggml_nelements(t));
    std::vector<int64_t> out(ne, 0);
    if (ne == 0) return out;
    size_t view_off = 0;
    root_base_of(t, &view_off);
    auto raw = fetch_tensor_bytes(t);
    const uint8_t* ptr = raw.data() + view_off;
    if (t->type != GGML_TYPE_I32 && t->type != GGML_TYPE_I64) {
        throw std::invalid_argument("unsupported index type");
    }
    if (ggml_is_contiguous(t) && t->type == GGML_TYPE_I64) {
        std::memcpy(out.data(), ptr, ne * sizeof(int64_t));
        return out;
    }
    size_t idx = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const uint8_t* p = ptr + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    if (t->type == GGML_TYPE_I64) {
                        int64_t v = 0;
                        std::memcpy(&v, p, sizeof(int64_t));
                        out[idx++] = v;
                    } else {
                        int32_t v = 0;
                        std::memcpy(&v, p, sizeof(int32_t));
                        out[idx++] = static_cast<int64_t>(v);
                    }
                }
            }
        }
    }
    return out;
}

void store_f32_to_tensor(const ggml_tensor* t, const std::vector<float>& vals) {
    size_t ne = static_cast<size_t>(ggml_nelements(t));
    if (vals.size() != ne) throw std::invalid_argument("fallback output extent mismatch");
    if (ne == 0) return;
    if (ggml_is_contiguous(t) && t->type == GGML_TYPE_F32) {
        write_tensor_from_host(t, vals.data(), ne * sizeof(float));
        return;
    }
    if (ggml_is_contiguous(t) && (t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_BF16)) {
        std::vector<uint8_t> tmp(ne * 2u);
        for (size_t i = 0; i < ne; ++i) write_elem_from_f32(tmp.data(), t->type, i, vals[i]);
        write_tensor_from_host(t, tmp.data(), tmp.size());
        return;
    }
    // Non-contiguous view store
    size_t view_off = 0;
    const ggml_tensor* base = root_base_of(t, &view_off);
    auto raw = fetch_tensor_bytes(base);
    uint8_t* ptr = raw.data() + view_off;
    size_t idx = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    uint8_t* p = ptr + i3 * t->nb[3] + i2 * t->nb[2] + i1 * t->nb[1] + i0 * t->nb[0];
                    write_elem_from_f32(p, t->type, 0, vals[idx++]);
                }
            }
        }
    }
    write_tensor_from_host(base, raw.data(), raw.size());
}

} // namespace cv84x6::backend
