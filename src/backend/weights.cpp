#include "weights.hpp"
#include "buffer.hpp"
#include "common.hpp"
#include "workers.hpp"
#include "embedding_rows.hpp"
#include "half_pair.hpp"
#include "iq4_pack.hpp"
#include "cv84x6/jit_audio_encdec.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

bool map_ggml_quant_type(ggml_type tp, GgmlType& out) {
    switch (tp) {
        case GGML_TYPE_Q3_K: out = GgmlType::Q3_K; return true;
        case GGML_TYPE_Q4_K: out = GgmlType::Q4_K; return true;
        case GGML_TYPE_Q5_K: out = GgmlType::Q5_K; return true;
        case GGML_TYPE_Q6_K: out = GgmlType::Q6_K; return true;
        case GGML_TYPE_Q8_0: out = GgmlType::Q8_0; return true;
        case GGML_TYPE_Q4_0: out = GgmlType::Q4_0; return true;
        case GGML_TYPE_Q4_1: out = GgmlType::Q4_1; return true;
        case GGML_TYPE_Q5_0: out = GgmlType::Q5_0; return true;
        case GGML_TYPE_Q5_1: out = GgmlType::Q5_1; return true;
        case GGML_TYPE_IQ3_S: out = GgmlType::IQ3_S; return true;
        case GGML_TYPE_IQ4_NL: out = GgmlType::IQ4_NL; return true;
        case GGML_TYPE_IQ4_XS: out = GgmlType::IQ4_XS; return true;
        case GGML_TYPE_MXFP4: out = GgmlType::MXFP4; return true;
        case GGML_TYPE_NVFP4: out = GgmlType::NVFP4; return true;
        default: return false;
    }
}

bool is_repackable_weight(const ggml_tensor* t) {
    if (!t) return false;
    GgmlType gt{};
    if (!map_ggml_quant_type(t->type, gt)) return false;
    if (t->ne[2] < 1 || t->ne[3] != 1) return false;
    const uint64_t K = static_cast<uint64_t>(t->ne[0]);
    const uint64_t N = static_cast<uint64_t>(t->ne[1]);
    if (N == 0 || K == 0 || (K % 32u) != 0) return false;
    if (gt == GgmlType::NVFP4 && (K % 64u) != 0) {
        return false;
    }
    if ((gt == GgmlType::Q5_K || gt == GgmlType::Q6_K) && (K % 128u) != 0) {
        return false;
    }
    if ((gt == GgmlType::Q3_K || gt == GgmlType::IQ3_S || gt == GgmlType::IQ4_XS) &&
        (K % 256u) != 0) {
        return false;
    }
    return true;
}

inline uint16_t sym_zp_for_ggml_type(ggml_type t) {
    if (t == GGML_TYPE_MXFP4 || t == GGML_TYPE_NVFP4) return kSymZpMxfp4;
    if (env_flag("CV84X6_DISABLE_SYM_SCALE_2B")) return 0;
    if (t == GGML_TYPE_Q4_0) return kSymZpQ4_0;
    if (t == GGML_TYPE_Q5_0) return kSymZpQ5_0;
    if (t == GGML_TYPE_Q8_0) return kSymZpQ8_0;
    return 0;
}

void calc_repacked_layout(const ggml_tensor* t, size_t& out_w_bytes, size_t& out_q_offset, size_t& out_q_bytes,
                          size_t& out_expert_stride, size_t& out_total_bytes, uint32_t& out_bits,
                          uint32_t& out_group_size) {
    const size_t K = static_cast<size_t>(t->ne[0]);
    const size_t N = static_cast<size_t>(t->ne[1]);
    const size_t E = static_cast<size_t>(std::max<int64_t>(1, t->ne[2]));
    out_group_size = 32u;
    switch (t->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_MXFP4:
            out_bits = 4u;
            out_w_bytes = N * (K / 2u);
            break;
        case GGML_TYPE_NVFP4:
            out_group_size = 16u;
            out_bits = 4u;
            out_w_bytes = N * (K / 2u);
            break;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
            out_bits = 5u;
            out_w_bytes = N * (K / 2u) + N * (K / 8u);
            break;
        case GGML_TYPE_Q5_K:
            // Split-plane W5-g32 supports K % 128 == 0 (full 256-elem superblocks and 128-elem half-superblocks).
            if (K % 128u != 0 || ((K % 256u != 0) && env_flag("CV84X6_NO_SUBBLOCK_W5"))) {
                out_bits = 8u;
                out_w_bytes = N * K;
                break;
            }
            out_bits = 5u;
            out_w_bytes = N * (K / 2u) + N * (K / 8u);
            break;
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            // IQ4 split-plane W5 requires K % 256 == 0; fall back to lossless W8-g32 for partial 256-element tiles.
            if (K % 256u != 0) {
                out_bits = 8u;
                out_w_bytes = N * K;
                break;
            }
            out_bits = 5u;
            out_w_bytes = N * (K / 2u) + N * (K / 8u);
            break;
        case GGML_TYPE_Q6_K:
            // Split-plane W6-g16 natively partitions into independent 128-element half-superblocks.
            if (K % 128u != 0 || ((K % 256u != 0) && env_flag("CV84X6_NO_SUBBLOCK_W5"))) {
                out_bits = 8u;
                out_w_bytes = N * K;
                break;
            }
            out_bits = 6u;
            out_w_bytes = N * (K / 2u) + N * (K / 4u);
            break;
        case GGML_TYPE_Q3_K:
            // Split-plane W6 requires K % 256 == 0; fall back to lossless W8-g32 for partial 256-element tiles.
            if (K % 256u != 0) {
                out_bits = 8u;
                out_w_bytes = N * K;
                break;
            }
            out_bits = 6u;
            out_w_bytes = N * (K / 2u) + N * (K / 4u);
            break;
        case GGML_TYPE_Q8_0:
        default:
            out_bits = 8u;
            out_w_bytes = N * K;
            break;
    }
    const uint16_t sym_zp = sym_zp_for_ggml_type(t->type);
    const size_t q_elem_bytes = (sym_zp != 0) ? sizeof(uint16_t) : sizeof(uint32_t);
    out_q_bytes = N * (K / out_group_size) * q_elem_bytes;
    const size_t q_align = (E > 1u) ? 256u : 4096u;
    out_q_offset = align_up_sz(out_w_bytes, q_align);
    out_expert_stride = align_up_sz(out_q_offset + out_q_bytes, q_align);
    out_total_bytes = align_up_sz(E * out_expert_stride, 4096u);
    if (E > 1u && !env_flag("CV84X6_MOE_HOST_ROUTE")) {
        MoeSlicedWeightLayout sl;
        const bool want_lm = !env_flag("CV84X6_NO_MOE_LANE_MAJOR");
        const uint32_t slice_mult =
            (std::strstr(t->name, ".ffn_gate_up_exps.") != nullptr) ? (2u * kCoreNum) : kCoreNum;
        if (plan_moe_sliced_weight_layout(static_cast<uint32_t>(N), static_cast<uint32_t>(K),
                                          static_cast<uint32_t>(E), out_bits, out_group_size,
                                          sym_zp, sl, want_lm, slice_mult)) {
            out_total_bytes = std::max(out_total_bytes, static_cast<size_t>(sl.total_bytes));
        }
    }
}

#ifdef CV84X6_ENABLE_BMLIB
// Use GGUF block boundaries, independent of architecture. Unnamed / custom
// tensors retain g32. A tied output weight is also a standalone projection.
std::string scale_group_key(const ggml_tensor* t) {
    const std::string name(t->name);
    if (name == "output.weight" || name == "token_embd.weight") return name;
    if (name.compare(0, 4, "blk.") != 0) return {};
    const auto end = name.find('.', 4);
    return end == std::string::npos ? std::string{} : name.substr(0, end);
}
#endif

static void scatter_rows_lane_major(uint8_t* dst_slice, const uint8_t* src_rows,
                                    uint32_t r_start, uint32_t nr, uint32_t slice_n, size_t row_bytes) {
    const size_t n_per_lane = slice_n / kNpuNum;
    for (uint32_t i = 0; i < nr; ++i) {
        const uint32_t row = r_start + i;
        const size_t lane = row % kNpuNum;
        const size_t s = row / kNpuNum;
        std::memcpy(dst_slice + (lane * n_per_lane + s) * row_bytes,
                    src_rows + static_cast<size_t>(i) * row_bytes, row_bytes);
    }
}

#ifdef CV84X6_ENABLE_BMLIB
namespace {

// Called under the buffer lock while loading. Keep the g32 allocation and
// plane starts. Only the scale row and expert pitch shrink, never the weights.
// Before promotion each offset must have been seen once and passed the raw
// FP16 check. No multi-K reduction changes are allowed for large projections.
void finish_scale_group(BufferContext& ctx, const ggml_tensor* tensor) {
    const auto it = ctx.scale_groups.find(scale_group_key(tensor));
    if (it == ctx.scale_groups.end()) return;
    auto& group = it->second;
    if (++group.eligible != group.offsets.size()) return;
    for (const auto off : group.offsets) {
        const auto mi = ctx.repacked_map.find(off);
        if (mi == ctx.repacked_map.end() || !mi->second.exact_g128 ||
            mi->second.group_size != 32u) return;
    }
    auto* data = static_cast<uint8_t*>(ctx.ion.map());
    std::vector<uint16_t> scale_buf;
    for (const auto off : group.offsets) {
        auto& m = ctx.repacked_map.at(off);
        auto& sl = m.moe_sliced;
        const size_t count = sl.enabled() ? sl.n_slices : m.E;
        const size_t stride = sl.enabled() ? sl.q_slice_stride : m.expert_stride;
        const size_t base = sl.enabled() ? sl.q_base : m.q_offset;
        const size_t ng = static_cast<size_t>(m.N) * m.E * (m.K / 32u) / count;
        for (size_t i = 0; i < count; ++i) {
            const size_t q = base + i * stride;
            if (data) {
                compact_g128_scales(reinterpret_cast<uint16_t*>(data + q), ng);
                ctx.ion.flush(q, ng / 4u * sizeof(uint16_t));
            } else {
                scale_buf.resize(ng);
                ctx.read_raw(q, scale_buf.data(), ng * sizeof(uint16_t));
                compact_g128_scales(scale_buf.data(), ng);
                ctx.write_raw(q, scale_buf.data(), ng / 4u * sizeof(uint16_t));
            }
        }
        if (sl.enabled()) {
            sl.ng /= 4;
            sl.q_exp_stride /= 4;
        }
        m.group_size = 128;
    }
    if (env_flag("CV84X6_GGML_DEBUG")) {
        std::fprintf(stderr, "[cv84x6-ggml] lossless g128 %s (%zu tensors)\n",
                     it->first.c_str(), group.offsets.size());
    }
    ctx.scale_groups.erase(it);
}

// Write disjoint row ranges straight into the final planes. A single flush publishes
// the tensor after the workers have joined. Keep the allocation layout independent
// of mmap availability so an unmappable heap can still use staged uploads.
bool pack_mapped_weight(IonBuffer& ion, const uint8_t* src, GgmlType type, const RepackOptions& options,
                        RepackedTensorInfo& meta, size_t total, bool sliced) {
    const uint32_t K = meta.K, N = meta.N, E = meta.E;
    const size_t base = meta.w_offset;
    if (base > ion.size() || total > ion.size() - base) {
        throw std::out_of_range("repacked tensor exceeds weight buffer");
    }
    auto* dst = static_cast<uint8_t*>(ion.map());
    if (!dst) return false;

    size_t bs = 0, ts = 0;
    ggml_type_block_info(type, bs, ts);
    const size_t row_bytes = (K / bs) * ts;
    auto& sl = meta.moe_sliced;
    if (sliced) {
        sl.w0_base += base;
        if (sl.p1_kb) sl.w1_base += base;
        sl.q_base += base;
    }

    // Bound temporary decoded weights even for vocabulary-sized projections.
    uint32_t rows = std::max(1u, (512u * 1024u) / K);
    if (sliced && sl.lane_major) {
        rows = align_up(std::max<uint32_t>(kNpuNum, rows), kNpuNum);
    }
    const uint32_t slice_rows = sliced ? sl.slice_n : N;
    const uint32_t tiles = div_up(slice_rows, rows);
    const size_t jobs = static_cast<size_t>(E) * (N / slice_rows) * tiles;
    g_thread_pool().parallel_for(jobs, 1u, [&](size_t begin, size_t end) {
        GgufTensorInfo info;
        info.ndim = 2;
        info.type = type;
        for (size_t job = begin; job < end; ++job) {
            const size_t e = job / tiles % E, slice = job / tiles / E;
            const uint32_t r = (job % tiles) * rows;
            const uint32_t nr = std::min(rows, slice_rows - r);
            info.shape = {nr, K};
            info.gguf_dims = {K, nr};
            info.nbytes = nr * row_bytes;
            info.data = src + ((e * N + slice * slice_rows) + r) * row_bytes;
            if (type == GgmlType::NVFP4) {
                const size_t p0 = K / 2u;
                const size_t nb64 = K / 64u;
                const size_t ng_row = K / 16u;
                const size_t qb = ng_row * sizeof(uint16_t);
                const size_t off = e * meta.expert_stride;
                const size_t w0 = sliced ? sl.w0_base + slice * sl.w0_slice_stride + e * sl.w0_exp_stride
                                         : base + off;
                const size_t q = sliced ? sl.q_base + slice * sl.q_slice_stride + e * sl.q_exp_stride
                                        : meta.q_offset + off;
                const uint8_t* sp = info.data;
                if (sliced && sl.lane_major) {
                    const size_t n_per_lane = sl.slice_n / kNpuNum;
                    for (uint32_t i = 0; i < nr; ++i) {
                        const uint32_t row = r + i;
                        const size_t lm_idx = (row % kNpuNum) * n_per_lane + (row / kNpuNum);
                        uint8_t* dst_w = dst + w0 + lm_idx * p0;
                        uint16_t* dst_s = reinterpret_cast<uint16_t*>(dst + q + lm_idx * qb);
                        const uint8_t* sp_row = sp + static_cast<size_t>(i) * nb64 * 36u;
                        for (size_t b = 0; b < nb64; ++b) {
                            const uint8_t* blk = sp_row + b * 36u;
                            for (size_t s = 0; s < 4u; ++s) {
                                dst_s[b * 4u + s] = f32_to_bf16(ue4m3_to_fp32_half(blk[s]));
                            }
                            std::memcpy(dst_w + b * 32u, blk + 4u, 32u);
                        }
                    }
                } else {
                    uint8_t* dst_w = dst + w0 + r * p0;
                    uint16_t* dst_s = reinterpret_cast<uint16_t*>(dst + q + r * qb);
                    const size_t total_blks = static_cast<size_t>(nr) * nb64;
                    for (size_t b = 0; b < total_blks; ++b) {
                        const uint8_t* blk = sp + b * 36u;
                        for (size_t s = 0; s < 4u; ++s) {
                            dst_s[b * 4u + s] = f32_to_bf16(ue4m3_to_fp32_half(blk[s]));
                        }
                        std::memcpy(dst_w + b * 32u, blk + 4u, 32u);
                    }
                }
                continue;
            }
            if (type == GgmlType::MXFP4) {
                const size_t p0 = K / 2u;
                const size_t ng_row = K / 32u;
                const size_t qb = ng_row * sizeof(uint16_t);
                const size_t off = e * meta.expert_stride;
                const size_t w0 = sliced ? sl.w0_base + slice * sl.w0_slice_stride + e * sl.w0_exp_stride
                                         : base + off;
                const size_t q = sliced ? sl.q_base + slice * sl.q_slice_stride + e * sl.q_exp_stride
                                        : meta.q_offset + off;
                const uint8_t* sp = info.data;
                if (sliced && sl.lane_major) {
                    const size_t n_per_lane = sl.slice_n / kNpuNum;
                    for (uint32_t i = 0; i < nr; ++i) {
                        const uint32_t row = r + i;
                        const size_t lm_idx = (row % kNpuNum) * n_per_lane + (row / kNpuNum);
                        uint8_t* dst_w = dst + w0 + lm_idx * p0;
                        uint16_t* dst_s = reinterpret_cast<uint16_t*>(dst + q + lm_idx * qb);
                        const uint8_t* sp_row = sp + static_cast<size_t>(i) * ng_row * 17u;
                        for (size_t b = 0; b < ng_row; ++b) {
                            const uint8_t* blk = sp_row + b * 17u;
                            dst_s[b] = f32_to_bf16(e8m0_to_fp32_half(blk[0]));
                            std::memcpy(dst_w + b * 16u, blk + 1u, 16u);
                        }
                    }
                } else {
                    uint8_t* dst_w = dst + w0 + r * p0;
                    uint16_t* dst_s = reinterpret_cast<uint16_t*>(dst + q + r * qb);
                    const size_t total_blks = static_cast<size_t>(nr) * ng_row;
                    for (size_t b = 0; b < total_blks; ++b) {
                        const uint8_t* blk = sp + b * 17u;
                        dst_s[b] = f32_to_bf16(e8m0_to_fp32_half(blk[0]));
                        std::memcpy(dst_w + b * 16u, blk + 1u, 16u);
                    }
                }
                continue;
            }
#if defined(__aarch64__) && defined(__ARM_NEON)
            // Only complete dense W5 blocks have these three contiguous
            // planes. Partial IQ4_NL rows and expert layouts stay staged.
            if (E == 1 && !sliced && K % 256 == 0 && meta.weight_bits == 5 &&
                meta.group_size == 32 && !meta.sym_zp_bf16 &&
                (type == GgmlType::IQ4_XS || type == GgmlType::IQ4_NL)) {
                const auto pack = type == GgmlType::IQ4_XS ? detail::pack_iq4_planes<GgmlType::IQ4_XS>
                                                           : detail::pack_iq4_planes<GgmlType::IQ4_NL>;
                const size_t first = size_t(r) * K;
                if (pack(info.data, size_t(nr) * K / 256, dst + base + first / 2,
                         dst + base + size_t(N) * K / 2 + first / 8, dst + meta.q_offset + first / 8))
                    continue;
            }
#endif
            const auto part = repack_tensor_to_dq2(info, options);
            if (part.weight_bits != meta.weight_bits || part.sym_zp_bf16 != meta.sym_zp_bf16) {
                throw std::logic_error("repacked weight layout mismatch");
            }
            const size_t p0 = part.plane0_k_bytes(), p1 = part.plane1_k_bytes();
            const size_t qb = part.num_groups() * part.scale_elem_bytes();
            const size_t off = e * meta.expert_stride;
            const size_t w0 = sliced ? sl.w0_base + slice * sl.w0_slice_stride + e * sl.w0_exp_stride
                                     : base + off;
            const size_t w1 = sliced ? sl.w1_base + slice * sl.w1_slice_stride + e * sl.w1_exp_stride
                                     : w0 + N * p0;
            const size_t q = sliced ? sl.q_base + slice * sl.q_slice_stride + e * sl.q_exp_stride
                                    : meta.q_offset + off;
            const void* scales = part.has_sym_scale_2b() ? static_cast<const void*>(part.scale_bf16.data())
                                                        : static_cast<const void*>(part.scale_zp.data());
            if (sliced && sl.lane_major) {
                scatter_rows_lane_major(dst + w0, part.weights.data(), r, nr, sl.slice_n, p0);
                if (p1) {
                    if ((p1 % kEuBytes) == 0) {
                        scatter_rows_lane_major(dst + w1, part.weights.data() + nr * p0, r, nr, sl.slice_n, p1);
                    } else {
                        std::memcpy(dst + w1 + r * p1, part.weights.data() + nr * p0, nr * p1);
                    }
                }
                scatter_rows_lane_major(dst + q, static_cast<const uint8_t*>(scales), r, nr, sl.slice_n, qb);
            } else {
                std::memcpy(dst + w0 + r * p0, part.weights.data(), nr * p0);
                if (p1) std::memcpy(dst + w1 + r * p1, part.weights.data() + nr * p0, nr * p1);
                std::memcpy(dst + q + r * qb, scales, nr * qb);
            }
        }
    }, detail::WorkerPool::host_workers());
    ion.flush(base, total);
    return true;
}

} // namespace
#endif

void repack_and_upload_tensor(BufferContext* ctx, ggml_tensor* tensor, const uint8_t* raw_data) {
    GgmlType gt{};
    map_ggml_quant_type(tensor->type, gt);

    const uint32_t K = static_cast<uint32_t>(tensor->ne[0]);
    const uint32_t N = static_cast<uint32_t>(tensor->ne[1]);
    const uint32_t E = static_cast<uint32_t>(std::max<int64_t>(1, tensor->ne[2]));

    size_t exp_w = 0, q_rel = 0, exp_q = 0, exp_stride = 0, exp_tot = 0;
    uint32_t exp_bits = 0, exp_gs = 0;
    calc_repacked_layout(tensor, exp_w, q_rel, exp_q, exp_stride, exp_tot, exp_bits, exp_gs);

    RepackOptions ropts;
    ropts.compact_q5k = true;
    ropts.compact_q6k = true;
    ropts.compact_sym_scale = !env_flag("CV84X6_DISABLE_SYM_SCALE_2B");
    const uint16_t sym_zp = sym_zp_for_ggml_type(tensor->type);
#ifndef CV84X6_ENABLE_BMLIB
    int n_threads = static_cast<int>(std::max<unsigned>(1u, std::min<unsigned>(8u, std::thread::hardware_concurrency())));
#endif
    const uint64_t base_off = ctx->offset_of(tensor);

    RepackedTensorInfo meta;
    meta.w_offset = base_off;
    meta.q_offset = base_off + q_rel;
    meta.expert_stride = exp_stride;
    meta.N = N;
    meta.K = K;
    meta.E = E;
    meta.weight_bits = exp_bits;
    meta.group_size = exp_gs;
    meta.sym_zp_bf16 = sym_zp;
    meta.orig_type = tensor->type;

#ifdef CV84X6_ENABLE_BMLIB
    if (ggml_is_contiguous(tensor) && !env_flag("CV84X6_NO_DIRECT_PACK") &&
        !env_flag("CV84X6_NO_MMAP_ION")) {
        const bool want_lm = !env_flag("CV84X6_NO_MOE_LANE_MAJOR");
        const uint32_t slice_mult =
            (std::strstr(tensor->name, ".ffn_gate_up_exps.") != nullptr) ? (2u * kCoreNum) : kCoreNum;
        const bool sliced = E > 1u && !ctx->needs_expert_stride && !env_flag("CV84X6_MOE_HOST_ROUTE") &&
            plan_moe_sliced_weight_layout(N, K, E, exp_bits, exp_gs, sym_zp, meta.moe_sliced, want_lm, slice_mult);
        if (pack_mapped_weight(ctx->ion, raw_data, gt, ropts, meta, exp_tot, sliced)) {
            const bool fold = sym_zp && K <= 4096u && !env_flag("CV84X6_NO_G128") &&
                has_exact_g128_scales(gt, raw_data, ggml_nbytes(tensor), K);
            meta.exact_g128 = fold;
            std::lock_guard<std::mutex> lk(ctx->mu);
            ctx->repacked_map[base_off] = std::move(meta);
            if (fold) finish_scale_group(*ctx, tensor);
            return;
        }
    }
#endif
    if (E == 1u) {
#ifdef CV84X6_ENABLE_BMLIB
        // Bounded-RAM streaming parallel repack for non-mmap (PCIe EP) devices:
        // keeps host staging <= ~8 MiB even for 250K-vocab output/embedding weights.
        size_t bs = 0, ts = 0;
        ggml_type_block_info(gt, bs, ts);
        const size_t row_src_bytes = (K / bs) * ts;
        const size_t p0_kb = (exp_bits == 8u) ? K : (K / 2u);
        const size_t p1_kb = (exp_bits == 5u) ? (K / 8u) : ((exp_bits == 6u) ? (K / 4u) : 0u);
        const size_t q_elem_b = (sym_zp != 0) ? sizeof(uint16_t) : sizeof(uint32_t);
        const size_t q_row_b = (K / exp_gs) * q_elem_b;
        const size_t row_out_b = p0_kb + p1_kb + q_row_b;
        const uint32_t chunk_rows = std::max<uint32_t>(
            1u, std::min<uint32_t>(N, static_cast<uint32_t>((4ULL * 1024ULL * 1024ULL) / std::max<size_t>(1u, row_out_b))));
        const uint32_t tile_rows = std::max<uint32_t>(1u, (256u * 1024u) / std::max<uint32_t>(1u, K));
        std::vector<uint8_t> p0_buf(static_cast<size_t>(chunk_rows) * p0_kb);
        std::vector<uint8_t> p1_buf(p1_kb ? static_cast<size_t>(chunk_rows) * p1_kb : 0u);
        std::vector<uint8_t> q_buf(static_cast<size_t>(chunk_rows) * q_row_b);

        for (uint32_t r0 = 0; r0 < N; r0 += chunk_rows) {
            const uint32_t cur_rows = std::min(chunk_rows, N - r0);
            const uint32_t tiles = div_up(cur_rows, tile_rows);
            g_thread_pool().parallel_for(tiles, 1u, [&](size_t tb, size_t te) {
                GgufTensorInfo info;
                info.ndim = 2;
                info.type = gt;
                for (size_t ti = tb; ti < te; ++ti) {
                    const uint32_t lr = static_cast<uint32_t>(ti) * tile_rows;
                    const uint32_t nr = std::min(tile_rows, cur_rows - lr);
                    info.shape = {nr, K};
                    info.gguf_dims = {K, nr};
                    info.nbytes = static_cast<size_t>(nr) * row_src_bytes;
                    info.data = raw_data + static_cast<size_t>(r0 + lr) * row_src_bytes;
                    const auto part = repack_tensor_to_dq2(info, ropts);
                    if (part.weight_bits != meta.weight_bits || part.sym_zp_bf16 != meta.sym_zp_bf16) {
                        throw std::logic_error("repacked weight layout mismatch");
                    }
                    std::memcpy(p0_buf.data() + static_cast<size_t>(lr) * p0_kb, part.weights.data(),
                                static_cast<size_t>(nr) * p0_kb);
                    if (p1_kb) {
                        std::memcpy(p1_buf.data() + static_cast<size_t>(lr) * p1_kb,
                                    part.weights.data() + static_cast<size_t>(nr) * p0_kb,
                                    static_cast<size_t>(nr) * p1_kb);
                    }
                    const void* scales = part.has_sym_scale_2b()
                                             ? static_cast<const void*>(part.scale_bf16.data())
                                             : static_cast<const void*>(part.scale_zp.data());
                    std::memcpy(q_buf.data() + static_cast<size_t>(lr) * q_row_b, scales,
                                static_cast<size_t>(nr) * q_row_b);
                }
            }, detail::WorkerPool::host_workers());
            ctx->write_raw(base_off + static_cast<uint64_t>(r0) * p0_kb, p0_buf.data(),
                           static_cast<size_t>(cur_rows) * p0_kb);
            if (p1_kb) {
                ctx->write_raw(base_off + static_cast<uint64_t>(N) * p0_kb + static_cast<uint64_t>(r0) * p1_kb,
                               p1_buf.data(), static_cast<size_t>(cur_rows) * p1_kb);
            }
            ctx->write_raw(base_off + q_rel + static_cast<uint64_t>(r0) * q_row_b, q_buf.data(),
                           static_cast<size_t>(cur_rows) * q_row_b);
        }
#else
        GgufTensorInfo info;
        info.name = tensor->name;
        info.ndim = 2;
        info.gguf_dims = {K, N};
        info.shape = {N, K};
        info.type = gt;
        info.nbytes = ggml_nbytes(tensor);
        info.data = raw_data;
        Dq2PackedWeight packed = repack_tensor_to_dq2_parallel(info, n_threads, ropts);
        ctx->write_raw(base_off, packed.weights.data(), packed.weights.size());
        if (packed.has_sym_scale_2b()) {
            ctx->write_raw(base_off + q_rel, packed.scale_bf16.data(),
                           packed.scale_bf16.size() * sizeof(uint16_t));
        } else {
            ctx->write_raw(base_off + q_rel, packed.scale_zp.data(),
                           packed.scale_zp.size() * sizeof(uint32_t));
        }
        meta.weight_bits = packed.weight_bits;
        meta.group_size = packed.group_size;
        meta.sym_zp_bf16 = packed.sym_zp_bf16;
        meta.host_packed_exps.push_back(std::move(packed));
#endif
    } else {
        // 3D MoE expert tensor [K, N, E]: parallel repack in bounded chunks to keep Host RAM tiny!
        const size_t raw_slice_bytes = static_cast<size_t>(tensor->nb[2]);
        const uint32_t max_e_for_ram = static_cast<uint32_t>(
            std::max<size_t>(1u, (12ULL * 1024ULL * 1024ULL) / std::max<size_t>(1u, exp_stride)));
        const uint32_t chunk_e = std::min<uint32_t>(E, std::min<uint32_t>(16u, max_e_for_ram));
        MoeSlicedWeightLayout sl;
        const bool want_lm = !env_flag("CV84X6_NO_MOE_LANE_MAJOR");
        const uint32_t slice_mult =
            (std::strstr(tensor->name, ".ffn_gate_up_exps.") != nullptr) ? (2u * kCoreNum) : kCoreNum;
        const bool use_sliced =
#ifdef CV84X6_ENABLE_BMLIB
            !ctx->needs_expert_stride &&
#endif
            !env_flag("CV84X6_MOE_HOST_ROUTE") &&
            plan_moe_sliced_weight_layout(N, K, E, exp_bits, exp_gs, sym_zp, sl, want_lm, slice_mult);
#ifndef CV84X6_ENABLE_BMLIB
        meta.host_packed_exps.resize(E);
#endif
        if (use_sliced) {
            std::vector<uint8_t> w0_chunk(static_cast<size_t>(sl.n_slices) * chunk_e * sl.w0_exp_stride, 0);
            std::vector<uint8_t> w1_chunk(
                sl.p1_kb > 0 ? (static_cast<size_t>(sl.n_slices) * chunk_e * sl.w1_exp_stride) : 0u, 0);
            std::vector<uint8_t> q_chunk(static_cast<size_t>(sl.n_slices) * chunk_e * sl.q_exp_stride, 0);

            for (uint32_t e0 = 0; e0 < E; e0 += chunk_e) {
                const uint32_t cur_e = std::min(chunk_e, E - e0);
                g_thread_pool().parallel_for(cur_e, 1u, [&](size_t lb, size_t le_end) {
                    for (size_t le = lb; le < le_end; ++le) {
                        const uint32_t e = e0 + static_cast<uint32_t>(le);
                        GgufTensorInfo info;
                        info.name = tensor->name;
                        info.ndim = 2;
                        info.gguf_dims = {K, N};
                        info.shape = {N, K};
                        info.type = gt;
                        info.nbytes = raw_slice_bytes;
                        info.data = raw_data + static_cast<size_t>(e) * raw_slice_bytes;
                        Dq2PackedWeight packed = repack_tensor_to_dq2_parallel(info, 1, ropts);
                        const uint8_t* p0_src = packed.weights.data();
                        const uint8_t* p1_src = packed.weights.data() + packed.plane1_byte_offset();
                        const uint8_t* q_src = packed.has_sym_scale_2b()
                                                   ? reinterpret_cast<const uint8_t*>(packed.scale_bf16.data())
                                                   : reinterpret_cast<const uint8_t*>(packed.scale_zp.data());
                        for (uint32_t s = 0; s < sl.n_slices; ++s) {
                            uint8_t* w0_dst = w0_chunk.data() +
                                              (static_cast<size_t>(s) * cur_e + le) * sl.w0_exp_stride;
                            uint8_t* q_dst = q_chunk.data() +
                                             (static_cast<size_t>(s) * cur_e + le) * sl.q_exp_stride;
                            if (sl.lane_major) {
                                scatter_rows_lane_major(w0_dst, p0_src + static_cast<size_t>(s) * sl.w0_exp_stride,
                                                        0, sl.slice_n, sl.slice_n, sl.p0_kb);
                                if (sl.p1_kb > 0) {
                                    uint8_t* w1_dst = w1_chunk.data() +
                                                      (static_cast<size_t>(s) * cur_e + le) * sl.w1_exp_stride;
                                    if ((sl.p1_kb % kEuBytes) == 0) {
                                        scatter_rows_lane_major(w1_dst, p1_src + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                                0, sl.slice_n, sl.slice_n, sl.p1_kb);
                                    } else {
                                        std::memcpy(w1_dst, p1_src + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                    sl.w1_exp_stride);
                                    }
                                }
                                scatter_rows_lane_major(q_dst, q_src + static_cast<size_t>(s) * sl.q_exp_stride,
                                                        0, sl.slice_n, sl.slice_n,
                                                        static_cast<size_t>(sl.ng) * sl.q_elem_bytes);
                            } else {
                                std::memcpy(w0_dst, p0_src + static_cast<size_t>(s) * sl.w0_exp_stride,
                                            sl.w0_exp_stride);
                                if (sl.p1_kb > 0) {
                                    uint8_t* w1_dst = w1_chunk.data() +
                                                      (static_cast<size_t>(s) * cur_e + le) * sl.w1_exp_stride;
                                    std::memcpy(w1_dst, p1_src + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                sl.w1_exp_stride);
                                }
                                std::memcpy(q_dst, q_src + static_cast<size_t>(s) * sl.q_exp_stride,
                                            sl.q_exp_stride);
                            }
                        }
#ifndef CV84X6_ENABLE_BMLIB
                        meta.host_packed_exps[e] = std::move(packed);
#endif
                    }
                }, detail::WorkerPool::host_workers());
                for (uint32_t s = 0; s < sl.n_slices; ++s) {
                    ctx->write_raw(base_off + sl.w0_base + static_cast<uint64_t>(s) * sl.w0_slice_stride +
                                       static_cast<uint64_t>(e0) * sl.w0_exp_stride,
                                   w0_chunk.data() + static_cast<size_t>(s) * cur_e * sl.w0_exp_stride,
                                   static_cast<size_t>(cur_e) * sl.w0_exp_stride);
                    if (sl.p1_kb > 0) {
                        ctx->write_raw(base_off + sl.w1_base + static_cast<uint64_t>(s) * sl.w1_slice_stride +
                                           static_cast<uint64_t>(e0) * sl.w1_exp_stride,
                                       w1_chunk.data() + static_cast<size_t>(s) * cur_e * sl.w1_exp_stride,
                                       static_cast<size_t>(cur_e) * sl.w1_exp_stride);
                    }
                    ctx->write_raw(base_off + sl.q_base + static_cast<uint64_t>(s) * sl.q_slice_stride +
                                       static_cast<uint64_t>(e0) * sl.q_exp_stride,
                                   q_chunk.data() + static_cast<size_t>(s) * cur_e * sl.q_exp_stride,
                                   static_cast<size_t>(cur_e) * sl.q_exp_stride);
                }
            }
            sl.w0_base += base_off;
            if (sl.p1_kb > 0) sl.w1_base += base_off;
            sl.q_base += base_off;
            meta.moe_sliced = sl;
        } else {
            std::vector<uint8_t> chunk_buf(static_cast<size_t>(chunk_e) * exp_stride, 0);
            for (uint32_t e0 = 0; e0 < E; e0 += chunk_e) {
                const uint32_t cur_e = std::min(chunk_e, E - e0);
                g_thread_pool().parallel_for(cur_e, 1u, [&](size_t lb, size_t le_end) {
                    for (size_t le = lb; le < le_end; ++le) {
                        const uint32_t e = e0 + static_cast<uint32_t>(le);
                        GgufTensorInfo info;
                        info.name = tensor->name;
                        info.ndim = 2;
                        info.gguf_dims = {K, N};
                        info.shape = {N, K};
                        info.type = gt;
                        info.nbytes = raw_slice_bytes;
                        info.data = raw_data + static_cast<size_t>(e) * raw_slice_bytes;
                        Dq2PackedWeight packed = repack_tensor_to_dq2_parallel(info, 1, ropts);
                        uint8_t* dst = chunk_buf.data() + static_cast<size_t>(le) * exp_stride;
                        std::memcpy(dst, packed.weights.data(), packed.weights.size());
                        if (packed.has_sym_scale_2b()) {
                            std::memcpy(dst + q_rel, packed.scale_bf16.data(),
                                        packed.scale_bf16.size() * sizeof(uint16_t));
                        } else {
                            std::memcpy(dst + q_rel, packed.scale_zp.data(),
                                        packed.scale_zp.size() * sizeof(uint32_t));
                        }
#ifndef CV84X6_ENABLE_BMLIB
                        meta.host_packed_exps[e] = std::move(packed);
#endif
                    }
                }, detail::WorkerPool::host_workers());
                ctx->write_raw(base_off + static_cast<uint64_t>(e0) * exp_stride,
                               chunk_buf.data(), static_cast<size_t>(cur_e) * exp_stride);
            }
        }
    }

#ifndef CV84X6_ENABLE_BMLIB
    // In host mock mode, DQ2 simulation reads meta.host_packed_exps directly;
    // keep raw GGML bytes in host_mem so ggml_backend_tensor_get() round-trips cleanly.
    ctx->write_raw(base_off, raw_data, ggml_nbytes(tensor));
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->repacked_map[base_off] = std::move(meta);
    }
#else
    const bool fold = sym_zp && K <= 4096u && !env_flag("CV84X6_NO_G128") &&
                      has_exact_g128_scales(gt, raw_data, ggml_nbytes(tensor), K);
    meta.exact_g128 = fold;
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->repacked_map[base_off] = std::move(meta);
        if (fold) finish_scale_group(*ctx, tensor);
    }
#endif
}

void repack_and_upload_row_k_slices(const std::vector<BufferContext*>& rank_bufs,
                                    const std::vector<ggml_tensor*>& rank_views,
                                    const uint8_t* raw_full,
                                    ggml_type type,
                                    uint32_t K_full,
                                    uint32_t N,
                                    uint32_t E) {
    const size_t n_ranks = rank_bufs.size();
    if (n_ranks == 0 || rank_views.size() != n_ranks || (K_full % n_ranks) != 0) {
        throw std::invalid_argument("repack_and_upload_row_k_slices: invalid rank count or K");
    }
    GgmlType gt{};
    if (!map_ggml_quant_type(type, gt)) {
        throw std::invalid_argument("repack_and_upload_row_k_slices: unsupported quant type");
    }
    const uint32_t K_r = K_full / static_cast<uint32_t>(n_ranks);
    size_t bs = 0, ts = 0;
    ggml_type_block_info(gt, bs, ts);
    if ((K_full % bs) != 0 || (K_r % 32u) != 0) {
        throw std::invalid_argument("repack_and_upload_row_k_slices: unaligned K_full or K_r");
    }
    const size_t full_row_src_bytes = (static_cast<size_t>(K_full) / bs) * ts;
    const size_t full_exp_src_bytes = static_cast<size_t>(N) * full_row_src_bytes;

    struct RankLayout {
        uint64_t base_off = 0;
        size_t q_rel = 0;
        size_t exp_stride = 0;
        uint32_t bits = 0;
        uint32_t gs = 0;
        uint16_t sym_zp = 0;
        bool use_sliced = false;
        MoeSlicedWeightLayout sl{};
        RepackedTensorInfo meta{};
    };
    std::vector<RankLayout> rls(n_ranks);
    const bool want_lm = !env_flag("CV84X6_NO_MOE_LANE_MAJOR");
    const uint32_t slice_mult =
        (std::strstr(rank_views[0]->name, ".ffn_gate_up_exps.") != nullptr) ? (2u * kCoreNum) : kCoreNum;
    for (size_t r = 0; r < n_ranks; ++r) {
        auto& rl = rls[r];
        size_t exp_w = 0, exp_q = 0, exp_tot = 0;
        calc_repacked_layout(rank_views[r], exp_w, rl.q_rel, exp_q, rl.exp_stride, exp_tot, rl.bits, rl.gs);
        rl.sym_zp = sym_zp_for_ggml_type(type);
        rl.base_off = rank_bufs[r]->offset_of(rank_views[r]);
        rl.meta.w_offset = rl.base_off;
        rl.meta.q_offset = rl.base_off + rl.q_rel;
        rl.meta.expert_stride = rl.exp_stride;
        rl.meta.N = N;
        rl.meta.K = K_r;
        rl.meta.E = E;
        rl.meta.weight_bits = rl.bits;
        rl.meta.group_size = rl.gs;
        rl.meta.sym_zp_bf16 = rl.sym_zp;
        rl.meta.orig_type = type;
        if (E > 1u) {
            rl.use_sliced =
#ifdef CV84X6_ENABLE_BMLIB
                !rank_bufs[r]->needs_expert_stride &&
#endif
                !env_flag("CV84X6_MOE_HOST_ROUTE") &&
                plan_moe_sliced_weight_layout(N, K_r, E, rl.bits, rl.gs, rl.sym_zp, rl.sl, want_lm, slice_mult);
        }
#ifndef CV84X6_ENABLE_BMLIB
        rl.meta.host_packed_exps.resize(E);
#endif
    }

    const uint32_t exp_bits = rls[0].bits;
    const uint32_t exp_gs = rls[0].gs;
    const uint16_t sym_zp = rls[0].sym_zp;

    // Lossless DQ2 unpack on full K: compact split-plane W5-g32 / W6-g16 whenever K_r % 128 == 0,
    // W4-g32 for Q4_K/IQ3_S, or lossless W8-g32 fallback for narrower K_r (< 128 or odd % 128).
    RepackOptions ropts;
    ropts.compact_q5k = (exp_bits == 5u);
    ropts.compact_q6k = (exp_bits == 6u);
    ropts.compact_sym_scale = !env_flag("CV84X6_DISABLE_SYM_SCALE_2B");

    const size_t p0_full = (exp_bits == 8u) ? K_full : (K_full / 2u);
    const size_t p0_r = (exp_bits == 8u) ? K_r : (K_r / 2u);
    const size_t p1_full = (exp_bits == 5u) ? (K_full / 8u) : ((exp_bits == 6u) ? (K_full / 4u) : 0u);
    const size_t p1_r = (exp_bits == 5u) ? (K_r / 8u) : ((exp_bits == 6u) ? (K_r / 4u) : 0u);
    const bool w5_half_pack = (exp_bits == 5u && (K_r % 256u) == 128u);
    const size_t q_elem_b = (sym_zp != 0) ? sizeof(uint16_t) : sizeof(uint32_t);
    const size_t ng_full = K_full / exp_gs;
    const size_t ng_r = K_r / exp_gs;
    const size_t q_row_full = ng_full * q_elem_b;
    const size_t q_row_r = ng_r * q_elem_b;

    auto extract_rank_slice = [&](const Dq2PackedWeight& full, uint32_t rows, size_t r,
                                  uint8_t* dst_w0, uint8_t* dst_w1, uint8_t* dst_q) {
        if (full.weight_bits != exp_bits || full.group_size != exp_gs ||
            full.plane1_k_bytes() != p1_full || full.sym_zp_bf16 != sym_zp) {
            throw std::logic_error("repack_and_upload_row_k_slices: repacked layout mismatch");
        }
        const uint8_t* w0_src = full.weights.data();
        const uint8_t* w1_src = (p1_full > 0u) ? (full.weights.data() + full.plane1_byte_offset()) : nullptr;
        const uint8_t* q_src = full.has_sym_scale_2b()
                                   ? reinterpret_cast<const uint8_t*>(full.scale_bf16.data())
                                   : reinterpret_cast<const uint8_t*>(full.scale_zp.data());
        const uint32_t nh_r = K_r / 128u;
        for (uint32_t row = 0; row < rows; ++row) {
            std::memcpy(dst_w0 + static_cast<size_t>(row) * p0_r,
                        w0_src + static_cast<size_t>(row) * p0_full + r * p0_r, p0_r);
            if (p1_r > 0u) {
                uint8_t* d1 = dst_w1 + static_cast<size_t>(row) * p1_r;
                const uint8_t* s1_row = w1_src + static_cast<size_t>(row) * p1_full;
                if (w5_half_pack) {
                    for (uint32_t hb = 0; hb < nh_r; ++hb) {
                        const uint32_t h_idx = static_cast<uint32_t>(r) * nh_r + hb;
                        const uint32_t sb = h_idx >> 1;
                        const uint32_t shift = (h_idx & 1u) ? 4u : 0u;
                        const uint8_t* qh = s1_row + static_cast<size_t>(sb) * 32u;
                        uint8_t* whi = d1 + static_cast<size_t>(hb) * 16u;
                        for (uint32_t l = 0; l < 16u; ++l) {
                            const uint8_t lo_nib = static_cast<uint8_t>((qh[l] >> shift) & 0x0Fu);
                            const uint8_t hi_nib = static_cast<uint8_t>((qh[l + 16u] >> shift) & 0x0Fu);
                            whi[l] = static_cast<uint8_t>(lo_nib | (hi_nib << 4u));
                        }
                    }
                } else {
                    std::memcpy(d1, s1_row + r * p1_r, p1_r);
                }
            }
            std::memcpy(dst_q + static_cast<size_t>(row) * q_row_r,
                        q_src + static_cast<size_t>(row) * q_row_full + r * q_row_r, q_row_r);
        }
    };

    if (E == 1u) {
        const size_t row_out_b = p0_r + p1_r + q_row_r;
        const uint32_t chunk_rows = std::max<uint32_t>(
            1u, std::min<uint32_t>(N, static_cast<uint32_t>(
                                          (4ULL * 1024ULL * 1024ULL) /
                                          std::max<size_t>(1u, row_out_b * n_ranks))));
        const uint32_t tile_rows = std::max<uint32_t>(1u, (256u * 1024u) / std::max<uint32_t>(1u, K_full));
        std::vector<std::vector<uint8_t>> w0_chunks(n_ranks);
        std::vector<std::vector<uint8_t>> w1_chunks(n_ranks);
        std::vector<std::vector<uint8_t>> q_chunks(n_ranks);
        for (size_t r = 0; r < n_ranks; ++r) {
            w0_chunks[r].resize(static_cast<size_t>(chunk_rows) * p0_r);
            if (p1_r > 0u) w1_chunks[r].resize(static_cast<size_t>(chunk_rows) * p1_r);
            q_chunks[r].resize(static_cast<size_t>(chunk_rows) * q_row_r);
#ifndef CV84X6_ENABLE_BMLIB
            auto& hp = rls[r].meta.host_packed_exps[0];
            hp.N = N;
            hp.K = K_r;
            hp.group_size = exp_gs;
            hp.weight_bits = exp_bits;
            hp.sym_zp_bf16 = sym_zp;
            hp.weights.resize(static_cast<size_t>(N) * (p0_r + p1_r));
            if (sym_zp != 0) hp.scale_bf16.resize(static_cast<size_t>(N) * ng_r);
            else hp.scale_zp.resize(static_cast<size_t>(N) * ng_r);
#endif
        }
        for (uint32_t r0 = 0; r0 < N; r0 += chunk_rows) {
            const uint32_t cur_rows = std::min(chunk_rows, N - r0);
            const uint32_t tiles = div_up(cur_rows, tile_rows);
            g_thread_pool().parallel_for(tiles, 1u, [&](size_t tb, size_t te) {
                GgufTensorInfo info;
                info.ndim = 2;
                info.type = gt;
                for (size_t ti = tb; ti < te; ++ti) {
                    const uint32_t lr = static_cast<uint32_t>(ti) * tile_rows;
                    const uint32_t nr = std::min(tile_rows, cur_rows - lr);
                    info.shape = {nr, K_full};
                    info.gguf_dims = {K_full, nr};
                    info.nbytes = static_cast<size_t>(nr) * full_row_src_bytes;
                    info.data = raw_full + static_cast<size_t>(r0 + lr) * full_row_src_bytes;
                    const auto full = repack_tensor_to_dq2(info, ropts);
                    for (size_t r = 0; r < n_ranks; ++r) {
                        extract_rank_slice(full, nr, r,
                                           w0_chunks[r].data() + static_cast<size_t>(lr) * p0_r,
                                           p1_r ? (w1_chunks[r].data() + static_cast<size_t>(lr) * p1_r) : nullptr,
                                           q_chunks[r].data() + static_cast<size_t>(lr) * q_row_r);
                    }
                }
            }, detail::WorkerPool::host_workers());
            for (size_t r = 0; r < n_ranks; ++r) {
                rank_bufs[r]->write_raw(rls[r].base_off + static_cast<uint64_t>(r0) * p0_r,
                                        w0_chunks[r].data(), static_cast<size_t>(cur_rows) * p0_r);
                if (p1_r > 0u) {
                    rank_bufs[r]->write_raw(rls[r].base_off + static_cast<uint64_t>(N) * p0_r +
                                                static_cast<uint64_t>(r0) * p1_r,
                                            w1_chunks[r].data(), static_cast<size_t>(cur_rows) * p1_r);
                }
                rank_bufs[r]->write_raw(rls[r].base_off + rls[r].q_rel + static_cast<uint64_t>(r0) * q_row_r,
                                        q_chunks[r].data(), static_cast<size_t>(cur_rows) * q_row_r);
#ifndef CV84X6_ENABLE_BMLIB
                auto& hp = rls[r].meta.host_packed_exps[0];
                std::memcpy(hp.weights.data() + static_cast<size_t>(r0) * p0_r,
                            w0_chunks[r].data(), static_cast<size_t>(cur_rows) * p0_r);
                if (p1_r > 0u) {
                    std::memcpy(hp.weights.data() + static_cast<size_t>(N) * p0_r +
                                    static_cast<size_t>(r0) * p1_r,
                                w1_chunks[r].data(), static_cast<size_t>(cur_rows) * p1_r);
                }
                if (sym_zp != 0) {
                    std::memcpy(hp.scale_bf16.data() + static_cast<size_t>(r0) * ng_r,
                                q_chunks[r].data(), static_cast<size_t>(cur_rows) * q_row_r);
                } else {
                    std::memcpy(hp.scale_zp.data() + static_cast<size_t>(r0) * ng_r,
                                q_chunks[r].data(), static_cast<size_t>(cur_rows) * q_row_r);
                }
#endif
            }
        }
    } else {
        const uint32_t max_e_for_ram = static_cast<uint32_t>(
            std::max<size_t>(1u, (12ULL * 1024ULL * 1024ULL) /
                                     std::max<size_t>(1u, rls[0].exp_stride * n_ranks)));
        const uint32_t chunk_e = std::min<uint32_t>(E, std::min<uint32_t>(16u, max_e_for_ram));
        const bool all_sliced = rls[0].use_sliced;
        if (all_sliced) {
            const auto& sl0 = rls[0].sl;
            std::vector<std::vector<uint8_t>> w0_chunks(n_ranks);
            std::vector<std::vector<uint8_t>> w1_chunks(n_ranks);
            std::vector<std::vector<uint8_t>> q_chunks(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                w0_chunks[r].assign(static_cast<size_t>(sl0.n_slices) * chunk_e * sl0.w0_exp_stride, 0);
                if (sl0.p1_kb > 0u) {
                    w1_chunks[r].assign(static_cast<size_t>(sl0.n_slices) * chunk_e * sl0.w1_exp_stride, 0);
                }
                q_chunks[r].assign(static_cast<size_t>(sl0.n_slices) * chunk_e * sl0.q_exp_stride, 0);
            }
            for (uint32_t e0 = 0; e0 < E; e0 += chunk_e) {
                const uint32_t cur_e = std::min(chunk_e, E - e0);
                g_thread_pool().parallel_for(cur_e, 1u, [&](size_t lb, size_t le_end) {
                    std::vector<uint8_t> w0_tmp(static_cast<size_t>(N) * p0_r);
                    std::vector<uint8_t> w1_tmp(p1_r ? (static_cast<size_t>(N) * p1_r) : 0u);
                    std::vector<uint8_t> q_tmp(static_cast<size_t>(N) * q_row_r);
                    for (size_t le = lb; le < le_end; ++le) {
                        const uint32_t e = e0 + static_cast<uint32_t>(le);
                        GgufTensorInfo info;
                        info.name = rank_views[0]->name;
                        info.ndim = 2;
                        info.gguf_dims = {K_full, N};
                        info.shape = {N, K_full};
                        info.type = gt;
                        info.nbytes = full_exp_src_bytes;
                        info.data = raw_full + static_cast<size_t>(e) * full_exp_src_bytes;
                        const auto full = repack_tensor_to_dq2(info, ropts);
                        for (size_t r = 0; r < n_ranks; ++r) {
                            extract_rank_slice(full, N, r, w0_tmp.data(),
                                               p1_r ? w1_tmp.data() : nullptr, q_tmp.data());
                            const auto& sl = rls[r].sl;
                            for (uint32_t s = 0; s < sl.n_slices; ++s) {
                                uint8_t* w0_dst = w0_chunks[r].data() +
                                                  (static_cast<size_t>(s) * cur_e + le) * sl.w0_exp_stride;
                                uint8_t* q_dst = q_chunks[r].data() +
                                                 (static_cast<size_t>(s) * cur_e + le) * sl.q_exp_stride;
                                if (sl.lane_major) {
                                    scatter_rows_lane_major(w0_dst,
                                                            w0_tmp.data() + static_cast<size_t>(s) * sl.w0_exp_stride,
                                                            0, sl.slice_n, sl.slice_n, sl.p0_kb);
                                    if (sl.p1_kb > 0u) {
                                        uint8_t* w1_dst = w1_chunks[r].data() +
                                                          (static_cast<size_t>(s) * cur_e + le) * sl.w1_exp_stride;
                                        if ((sl.p1_kb % kEuBytes) == 0u) {
                                            scatter_rows_lane_major(
                                                w1_dst, w1_tmp.data() + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                0, sl.slice_n, sl.slice_n, sl.p1_kb);
                                        } else {
                                            std::memcpy(w1_dst, w1_tmp.data() + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                        sl.w1_exp_stride);
                                        }
                                    }
                                    scatter_rows_lane_major(q_dst,
                                                            q_tmp.data() + static_cast<size_t>(s) * sl.q_exp_stride,
                                                            0, sl.slice_n, sl.slice_n,
                                                            static_cast<size_t>(sl.ng) * sl.q_elem_bytes);
                                } else {
                                    std::memcpy(w0_dst, w0_tmp.data() + static_cast<size_t>(s) * sl.w0_exp_stride,
                                                sl.w0_exp_stride);
                                    if (sl.p1_kb > 0u) {
                                        uint8_t* w1_dst = w1_chunks[r].data() +
                                                          (static_cast<size_t>(s) * cur_e + le) * sl.w1_exp_stride;
                                        std::memcpy(w1_dst, w1_tmp.data() + static_cast<size_t>(s) * sl.w1_exp_stride,
                                                    sl.w1_exp_stride);
                                    }
                                    std::memcpy(q_dst, q_tmp.data() + static_cast<size_t>(s) * sl.q_exp_stride,
                                                sl.q_exp_stride);
                                }
                            }
#ifndef CV84X6_ENABLE_BMLIB
                            auto& hp = rls[r].meta.host_packed_exps[e];
                            hp.N = N;
                            hp.K = K_r;
                            hp.group_size = exp_gs;
                            hp.weight_bits = exp_bits;
                            hp.sym_zp_bf16 = sym_zp;
                            hp.weights.resize(w0_tmp.size() + w1_tmp.size());
                            std::memcpy(hp.weights.data(), w0_tmp.data(), w0_tmp.size());
                            if (!w1_tmp.empty()) {
                                std::memcpy(hp.weights.data() + w0_tmp.size(), w1_tmp.data(), w1_tmp.size());
                            }
                            if (sym_zp != 0) {
                                hp.scale_bf16.resize(static_cast<size_t>(N) * ng_r);
                                std::memcpy(hp.scale_bf16.data(), q_tmp.data(), q_tmp.size());
                            } else {
                                hp.scale_zp.resize(static_cast<size_t>(N) * ng_r);
                                std::memcpy(hp.scale_zp.data(), q_tmp.data(), q_tmp.size());
                            }
#endif
                        }
                    }
                }, detail::WorkerPool::host_workers());
                for (size_t r = 0; r < n_ranks; ++r) {
                    const auto& sl = rls[r].sl;
                    for (uint32_t s = 0; s < sl.n_slices; ++s) {
                        rank_bufs[r]->write_raw(
                            rls[r].base_off + sl.w0_base + static_cast<uint64_t>(s) * sl.w0_slice_stride +
                                static_cast<uint64_t>(e0) * sl.w0_exp_stride,
                            w0_chunks[r].data() + static_cast<size_t>(s) * cur_e * sl.w0_exp_stride,
                            static_cast<size_t>(cur_e) * sl.w0_exp_stride);
                        if (sl.p1_kb > 0u) {
                            rank_bufs[r]->write_raw(
                                rls[r].base_off + sl.w1_base + static_cast<uint64_t>(s) * sl.w1_slice_stride +
                                    static_cast<uint64_t>(e0) * sl.w1_exp_stride,
                                w1_chunks[r].data() + static_cast<size_t>(s) * cur_e * sl.w1_exp_stride,
                                static_cast<size_t>(cur_e) * sl.w1_exp_stride);
                        }
                        rank_bufs[r]->write_raw(
                            rls[r].base_off + sl.q_base + static_cast<uint64_t>(s) * sl.q_slice_stride +
                                static_cast<uint64_t>(e0) * sl.q_exp_stride,
                            q_chunks[r].data() + static_cast<size_t>(s) * cur_e * sl.q_exp_stride,
                            static_cast<size_t>(cur_e) * sl.q_exp_stride);
                    }
                }
            }
            for (size_t r = 0; r < n_ranks; ++r) {
                rls[r].sl.w0_base += rls[r].base_off;
                if (rls[r].sl.p1_kb > 0u) rls[r].sl.w1_base += rls[r].base_off;
                rls[r].sl.q_base += rls[r].base_off;
                rls[r].meta.moe_sliced = rls[r].sl;
            }
        } else {
            std::vector<std::vector<uint8_t>> chunk_bufs(n_ranks);
            for (size_t r = 0; r < n_ranks; ++r) {
                chunk_bufs[r].assign(static_cast<size_t>(chunk_e) * rls[r].exp_stride, 0);
            }
            for (uint32_t e0 = 0; e0 < E; e0 += chunk_e) {
                const uint32_t cur_e = std::min(chunk_e, E - e0);
                g_thread_pool().parallel_for(cur_e, 1u, [&](size_t lb, size_t le_end) {
                    for (size_t le = lb; le < le_end; ++le) {
                        const uint32_t e = e0 + static_cast<uint32_t>(le);
                        GgufTensorInfo info;
                        info.name = rank_views[0]->name;
                        info.ndim = 2;
                        info.gguf_dims = {K_full, N};
                        info.shape = {N, K_full};
                        info.type = gt;
                        info.nbytes = full_exp_src_bytes;
                        info.data = raw_full + static_cast<size_t>(e) * full_exp_src_bytes;
                        const auto full = repack_tensor_to_dq2(info, ropts);
                        for (size_t r = 0; r < n_ranks; ++r) {
                            uint8_t* dst = chunk_bufs[r].data() + static_cast<size_t>(le) * rls[r].exp_stride;
                            uint8_t* dst_w1 = (p1_r > 0u) ? (dst + static_cast<size_t>(N) * p0_r) : nullptr;
                            extract_rank_slice(full, N, r, dst, dst_w1, dst + rls[r].q_rel);
#ifndef CV84X6_ENABLE_BMLIB
                            auto& hp = rls[r].meta.host_packed_exps[e];
                            hp.N = N;
                            hp.K = K_r;
                            hp.group_size = exp_gs;
                            hp.weight_bits = exp_bits;
                            hp.sym_zp_bf16 = sym_zp;
                            hp.weights.assign(dst, dst + static_cast<size_t>(N) * (p0_r + p1_r));
                            if (sym_zp != 0) {
                                hp.scale_bf16.resize(static_cast<size_t>(N) * ng_r);
                                std::memcpy(hp.scale_bf16.data(), dst + rls[r].q_rel,
                                            static_cast<size_t>(N) * q_row_r);
                            } else {
                                hp.scale_zp.resize(static_cast<size_t>(N) * ng_r);
                                std::memcpy(hp.scale_zp.data(), dst + rls[r].q_rel,
                                            static_cast<size_t>(N) * q_row_r);
                            }
#endif
                        }
                    }
                }, detail::WorkerPool::host_workers());
                for (size_t r = 0; r < n_ranks; ++r) {
                    rank_bufs[r]->write_raw(rls[r].base_off + static_cast<uint64_t>(e0) * rls[r].exp_stride,
                                            chunk_bufs[r].data(), static_cast<size_t>(cur_e) * rls[r].exp_stride);
                }
            }
        }
    }

    for (size_t r = 0; r < n_ranks; ++r) {
        std::lock_guard<std::mutex> lk(rank_bufs[r]->mu);
        rank_bufs[r]->repacked_map[rls[r].base_off] = std::move(rls[r].meta);
    }
}

#ifdef CV84X6_ENABLE_BMLIB
std::shared_ptr<IonBuffer> BufferContext::pack_half(BareRuntime& rt, const std::vector<HalfProjection>& parts,
                                                    bool pair, bool mmap) {
    std::lock_guard<std::mutex> lk(mu);
    if (half_terms && half_paired == pair && half_layout == parts) return half_terms;
    for (const auto& p : parts) {
        if (!p.width || !p.rows || p.source > size || p.source % 2 ||
            uint64_t(p.rows) * p.width > (size - p.source) / 2 ||
            uint64_t(p.rows) * p.width > (SIZE_MAX - p.dest) / (pair ? 4 : 2))
            throw std::out_of_range("invalid FP16 source range");
    }
    half_terms.reset();
    auto packed = std::make_shared<IonBuffer>(rt.alloc_ion(parts.back().end(pair)));
    const auto* src = mmap ? static_cast<const uint16_t*>(ion.map()) : nullptr;
    auto* dst = mmap ? static_cast<uint16_t*>(packed->map()) : nullptr;
    auto convert = [pair](const HalfProjection& p, const uint16_t* x, uint16_t* y, uint32_t rows) {
        if (pair) {
            for (uint32_t row = 0; row < rows; ++row) {
                const size_t off = size_t(row) * p.width;
                detail::split_half_row(x + off, y + off * 2, p.width);
            }
        } else {
            detail::round_half_weights(x, y, size_t(rows) * p.width);
        }
    };
    if (src && dst) {
        g_thread_pool().parallel_for(parts.size(), 1, [&](size_t begin, size_t end) {
            for (size_t i = begin; i < end; ++i) {
                const auto& p = parts[i];
                ion.invalidate(p.source, uint64_t(p.rows) * p.width * 2);
                convert(p, src + p.source / 2, dst + p.dest / 2, p.rows);
                packed->flush(p.dest, p.end(pair) - p.dest);
            }
        });
    } else {
        // Bounded staging when the runtime cannot map either allocation.
        std::vector<uint16_t> input, output;
        const size_t terms = pair ? 2 : 1;
        for (const auto& p : parts) {
            for (uint32_t start = 0; start < p.rows;) {
                const uint32_t rows = std::min(p.rows - start, std::max(1u, 65536u / p.width));
                const uint64_t off = uint64_t(start) * p.width * 2;
                input.resize(size_t(rows) * p.width);
                output.resize(input.size() * terms);
                ion.download(input.data(), input.size() * 2, p.source + off);
                convert(p, input.data(), output.data(), rows);
                packed->upload(output.data(), output.size() * 2, p.dest + off * terms);
                start += rows;
            }
        }
    }
    half_layout = parts;
    half_paired = pair;
    half_terms = packed;
    return packed;
}

bool resolve_weight_meta(const ggml_tensor* t, BufferContext*& out_buf, RepackedTensorInfo& out_meta) {
    if (!t || !t->buffer) return false;
    out_buf = find_buffer(t->buffer);
    if (!out_buf) return false;
    uint64_t off = out_buf->offset_of(t);
    std::lock_guard<std::mutex> lk(out_buf->mu);
    auto it = out_buf->repacked_map.find(off);
    if (it == out_buf->repacked_map.end()) return false;
    out_meta = it->second;
    return true;
}

bool resolve_head_weight_meta(const ggml_tensor* t, BufferContext*& out_buf, RepackedTensorInfo& out_meta) {
    if (resolve_weight_meta(t, out_buf, out_meta)) return true;
    if (!t || !t->buffer || (t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16) ||
        !ggml_is_matrix(t) || !ggml_is_contiguous(t)) {
        return false;
    }
    out_buf = find_buffer(t->buffer);
    if (!out_buf) return false;
    out_meta = RepackedTensorInfo{};
    out_meta.orig_type = t->type;
    out_meta.K = static_cast<uint32_t>(t->ne[0]);
    out_meta.N = static_cast<uint32_t>(t->ne[1]);
    out_meta.E = 1;
    out_meta.group_size = 32;
    out_meta.weight_bits = 16;
    out_meta.w_offset = out_buf->offset_of(t);
    out_meta.q_offset = 0;
    out_meta.sym_zp_bf16 = 0;
    return true;
}

uint64_t ensure_gdn_conv_w_transposed_addr(BufferContext* wbuf, const ggml_tensor* conv_w, BareRuntime& rt) {
    uint64_t off = wbuf->offset_of(conv_w);
    std::lock_guard<std::mutex> lk(wbuf->mu);
    auto it = wbuf->transposed_conv_w.find(off);
    if (it != wbuf->transposed_conv_w.end()) {
        return it->second.device_addr();
    }
    // GGML ssm_conv1d.weight is [K=4, C=conv_dim] (i.e. C rows of 4 floats).
    // CV84X6 emit_gdn_core_4core expects time-major [4, conv_dim] F32!
    const uint32_t K = static_cast<uint32_t>(conv_w->ne[0]);
    const uint32_t C = static_cast<uint32_t>(conv_w->ne[1]);
    std::vector<float> raw(static_cast<size_t>(K) * C);
    wbuf->read_raw(off, raw.data(), raw.size() * sizeof(float));
    std::vector<float> tmaj(static_cast<size_t>(K) * C);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t k = 0; k < K; ++k) {
            tmaj[static_cast<size_t>(k) * C + c] = raw[static_cast<size_t>(c) * K + k];
        }
    }
    IonBuffer ib = rt.alloc_ion(tmaj.size() * sizeof(float));
    ib.upload(tmaj.data(), tmaj.size() * sizeof(float), 0);
    uint64_t addr = ib.device_addr();
    wbuf->transposed_conv_w.emplace(off, std::move(ib));
    return addr;
}

bool map_ggml_embd_type(ggml_type tp, GgmlType& out) {
    if (map_ggml_quant_type(tp, out)) return true;
    switch (tp) {
        case GGML_TYPE_F32: out = GgmlType::F32; return true;
        case GGML_TYPE_F16: out = GgmlType::F16; return true;
        case GGML_TYPE_BF16: out = GgmlType::BF16; return true;
        case GGML_TYPE_IQ4_NL: out = GgmlType::IQ4_NL; return true;
        default: return false;
    }
}

void dequant_embd_rows_to_bf16(const ggml_tensor* embd_w, GgmlType gt, const int32_t* tok_ids, uint32_t n_rows,
                               uint32_t hidden_size, float scale, uint16_t* dst_bf16) {
    detail::gather_embedding_rows(g_thread_pool(), static_cast<const uint8_t*>(embd_w->data),
                                  embd_w->ne[1], embd_w->nb[1], gt, tok_ids, n_rows, hidden_size,
                                  scale, dst_bf16, n_rows < 96 || !env_flag("CV84X6_NO_ROW_REUSE"));
}
#endif

} // namespace cv84x6::backend
