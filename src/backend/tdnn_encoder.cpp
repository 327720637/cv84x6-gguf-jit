#include "tdnn_encoder.hpp"
#include "buffer.hpp"
#include "conversion.hpp"
#include "tensor.hpp"
#include "cv84x6/jit_audio_encdec.hpp"
#include "cv84x6/jit_diffusion_2d.hpp"
#include "cv84x6/jit_matmul.hpp"
#include "cv84x6/jit_tdnn.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <vector>

namespace cv84x6::backend {

namespace {

constexpr uint8_t kTagTdnnWeights = 17u;

struct PackedConv2dEntry {
    Conv2dConfig cfg;
    Conv2dScratchPlan sp;
    uint64_t w_off = 0;
    uint64_t b_off = 0;
};

struct PackedRes2dEntry {
    PackedConv2dEntry conv1;
    PackedConv2dEntry conv2;
    bool has_shortcut = false;
    PackedConv2dEntry shortcut;
};

struct PackedTdnnLayerEntry {
    uint64_t nl1_a_off = 0;
    uint64_t nl1_shift_off = 0;
    uint64_t lin1_w_off = 0;
    uint64_t lin1_b_off = 0;
    uint64_t local_w_off = 0;
    uint64_t ctx1_w_off = 0;
    uint64_t ctx1_b_off = 0;
    uint64_t ctx2_w_off = 0;
    uint64_t ctx2_b_off = 0;
    uint32_t in_c = 0;
    uint32_t bn_c = 0;
    uint32_t ctx_c = 0;
    uint32_t growth_c = 0;
    uint32_t local_k = 3;
    uint32_t local_pad = 1;
    uint32_t local_dil = 1;
    uint32_t seg_len = 100;
};

struct PackedTdnnBlockEntry {
    std::vector<PackedTdnnLayerEntry> layers;
    uint64_t transit_a_off = 0;
    uint64_t transit_shift_off = 0;
    uint64_t transit_w_off = 0;
    uint32_t total_c = 0;
    uint32_t out_c = 0;
};

struct TdnnWeightSlab {
    uint64_t weight_key = 0;
    IonBuffer ion;
    PackedConv2dEntry stem_conv1;
    std::vector<PackedRes2dEntry> res2d;
    PackedConv2dEntry stem_conv2;
    uint64_t tdnn_w_off = 0;
    uint64_t tdnn_b_off = 0;
    uint32_t tdnn_k = 5;
    uint32_t tdnn_in_c = 0;
    uint32_t tdnn_out_c = 0;
    std::vector<PackedTdnnBlockEntry> blocks;
    uint64_t out_bn_a_off = 0;
    uint64_t out_bn_shift_off = 0;
    uint64_t dense_w_off = 0;
    uint64_t dense_b_off = 0;
    uint32_t dense_in_c = 0;
    uint32_t dense_out_c_pad = 0;
};

struct TdnnShapePlan {
    uint64_t plan_key = 0;
    uint32_t T = 0;
    uint32_t F = 0;
    uint32_t T1 = 0;
    uint32_t S = 0;
    uint32_t seg_len = 0;
    uint32_t out_dim = 0;
    std::vector<detail::StaticProgram> progs;
    IonBuffer act_ion;
    uint64_t off_in = 0;
    uint64_t off_out = 0;
};

std::vector<float> read_weight_as_f32(BufferContext* wbuf, const ggml_tensor* t) {
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    wbuf->read_raw(wbuf->offset_of(t), raw.data(), nbytes);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        std::memcpy(out.data(), raw.data(), nbytes);
    } else if (t->type == GGML_TYPE_F16) {
        const auto* p16 = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < n; ++i) out[i] = ggml_fp16_to_fp32(p16[i]);
    } else {
        bf16_to_f32_vec(reinterpret_cast<const uint16_t*>(raw.data()), out.data(), n);
    }
    return out;
}

void compute_bn_affine(BufferContext* wbuf, const MatchedFrozenBn& bn,
                       std::vector<float>& out_a, std::vector<float>& out_shift) {
    const auto mean = read_weight_as_f32(wbuf, bn.mean);
    const auto var = read_weight_as_f32(wbuf, bn.var);
    std::vector<float> w;
    std::vector<float> b;
    if (bn.w) w = read_weight_as_f32(wbuf, bn.w);
    if (bn.b) b = read_weight_as_f32(wbuf, bn.b);
    const size_t C = mean.size();
    out_a.resize(C);
    out_shift.resize(C);
    for (size_t c = 0; c < C; ++c) {
        const float sd = std::sqrt(var[c] + bn.eps);
        const float gamma = bn.w ? w[c] : 1.0f;
        const float beta = bn.b ? b[c] : 0.0f;
        const float a = gamma / sd;
        out_a[c] = a;
        out_shift[c] = beta - mean[c] * a;
    }
}

struct SlabBuilder {
    std::vector<uint8_t> buf;

    uint64_t append(const void* data, size_t nbytes, size_t align = 256u) {
        const size_t off = align_up_sz(buf.size(), align);
        buf.resize(off + nbytes, 0u);
        if (nbytes > 0) std::memcpy(buf.data() + off, data, nbytes);
        return static_cast<uint64_t>(off);
    }

    uint64_t append_f32(const std::vector<float>& v, uint32_t pad_len = 0) {
        const size_t n = std::max<size_t>(v.size(), pad_len);
        std::vector<float> tmp(n, 0.0f);
        std::copy(v.begin(), v.end(), tmp.begin());
        return append(tmp.data(), tmp.size() * sizeof(float));
    }

    uint64_t append_bf16(const std::vector<uint16_t>& v) {
        return append(v.data(), v.size() * sizeof(uint16_t));
    }
};

PackedConv2dEntry pack_bn_conv2d(BufferContext* wbuf, const MatchedBnConv2dOp& op,
                                 bool output_is_nchw, bool fuse_residual, bool act_after_res,
                                 DiffusionActKind post_act, SlabBuilder& sb) {
    PackedConv2dEntry e;
    e.cfg.N = 1;
    e.cfg.IC = op.ic;
    e.cfg.OC = op.oc;
    e.cfg.KH = op.kh;
    e.cfg.KW = op.kw;
    e.cfg.stride_h = op.stride_h;
    e.cfg.stride_w = op.stride_w;
    e.cfg.pad_top = op.pad_h;
    e.cfg.pad_bottom = op.pad_h;
    e.cfg.pad_left = op.pad_w;
    e.cfg.pad_right = op.pad_w;
    e.cfg.dil_h = op.dil_h;
    e.cfg.dil_w = op.dil_w;
    e.cfg.input_is_nchw = false;
    e.cfg.output_is_nchw = output_is_nchw;
    e.cfg.has_bias = true;
    e.cfg.fuse_residual = fuse_residual;
    e.cfg.act_after_residual = act_after_res;
    e.cfg.post_act = post_act;
    e.cfg.IH = 16; // Placeholder for k_pad/oc_pad computation (independent of IH/IW)
    e.cfg.IW = 16;
    e.sp = plan_conv2d_scratch(e.cfg);

    auto w_f32 = read_weight_as_f32(wbuf, op.weight);
    std::vector<float> a, shift;
    compute_bn_affine(wbuf, op.bn, a, shift);
    const size_t per_oc = static_cast<size_t>(op.ic) * op.kh * op.kw;
    for (uint32_t oc = 0; oc < op.oc; ++oc) {
        const float sc = a[oc];
        float* slice = w_f32.data() + static_cast<size_t>(oc) * per_oc;
        for (size_t i = 0; i < per_oc; ++i) slice[i] *= sc;
    }

    std::vector<uint16_t> w_bf16;
    repack_conv2d_weight_f32_to_bf16(w_f32.data(), op.kw, op.kh, op.ic, op.oc,
                                     e.sp.k_pad, e.sp.oc_pad, w_bf16);
    e.w_off = sb.append_bf16(w_bf16);
    e.b_off = sb.append_f32(shift, e.sp.oc_pad);
    return e;
}

uint64_t pack_k1_linear(BufferContext* wbuf, const ggml_tensor* w_t,
                        const MatchedFrozenBn* fold_bn, const ggml_tensor* raw_bias,
                        uint32_t K, uint32_t N, uint32_t K_pad, uint32_t N_pad,
                        SlabBuilder& sb, uint64_t* out_b_off) {
    auto w_f32 = read_weight_as_f32(wbuf, w_t);
    std::vector<float> bias_f32;
    if (fold_bn) {
        std::vector<float> a, shift;
        compute_bn_affine(wbuf, *fold_bn, a, shift);
        for (uint32_t oc = 0; oc < N; ++oc) {
            const float sc = a[oc];
            float* row = w_f32.data() + static_cast<size_t>(oc) * K;
            for (uint32_t ic = 0; ic < K; ++ic) row[ic] *= sc;
        }
        bias_f32 = std::move(shift);
    } else if (raw_bias) {
        bias_f32 = read_weight_as_f32(wbuf, raw_bias);
    }

    std::vector<uint16_t> w_bf16(static_cast<size_t>(N_pad) * K_pad, 0u);
    for (uint32_t oc = 0; oc < N; ++oc) {
        f32_to_bf16_vec(w_f32.data() + static_cast<size_t>(oc) * K,
                        w_bf16.data() + static_cast<size_t>(oc) * K_pad, K);
    }
    const uint64_t w_off = sb.append_bf16(w_bf16);
    if (out_b_off) {
        *out_b_off = bias_f32.empty() ? 0ULL : sb.append_f32(bias_f32, N_pad);
    }
    return w_off;
}

void emit_strided_row_copy_4core(MultiCoreCmdBuffer& cmd, uint32_t rows, uint32_t cols,
                                 uint32_t dst_row_stride, uint8_t tag_in, uint64_t off_in,
                                 uint8_t tag_out, uint64_t off_out, uint16_t msg_id) {
    const uint32_t num_cores = cmd.num_cores();
    const uint32_t base_r = rows / num_cores;
    const uint32_t rem_r = rows % num_cores;
    uint32_t cur = 0;
    for (uint32_t c = 0; c < num_cores; ++c) {
        const uint32_t rlen = base_r + (c < rem_r ? 1u : 0u);
        const uint32_t r0 = cur;
        cur += rlen;
        if (rlen == 0) continue;
        auto& st = cmd.core(c);
        const uint32_t max_h = 32768u;
        for (uint32_t r = 0; r < rlen; r += max_h) {
            const uint32_t tr = std::min(max_h, rlen - r);
            DmaTensorDesc d;
            d.stride_enable = 1;
            d.src_data_format = DmaFormat::Bf16;
            d.src_nsize = 1;
            d.src_csize = 1;
            d.src_hsize = static_cast<uint16_t>(tr);
            d.src_wsize = static_cast<uint16_t>(cols);
            d.src_nstride = tr * cols;
            d.src_cstride = tr * cols;
            d.src_hstride = cols;
            d.src_wstride = 1;
            d.dst_nsize = 1;
            d.dst_csize = 1;
            d.dst_hsize = static_cast<uint16_t>(tr);
            d.dst_wsize = static_cast<uint16_t>(cols);
            d.dst_nstride = tr * dst_row_stride;
            d.dst_cstride = tr * dst_row_stride;
            d.dst_hstride = dst_row_stride;
            d.dst_wstride = 1;
            d.src_addr = make_tagged_addr(tag_in, off_in + static_cast<uint64_t>(r0 + r) * cols * 2ULL);
            d.dst_addr = make_tagged_addr(tag_out, off_out + static_cast<uint64_t>(r0 + r) * dst_row_stride * 2ULL);
            st.emit_dma_tensor(d);
        }
    }
    cmd.emit_all_cores_barrier(msg_id);
}

uint64_t compute_weight_key(const BufferContext* wbuf, const MatchedConvTdnnPoolGraph& g) {
    uint64_t h = 0x54444e4e5754ULL ^ wbuf->base_addr;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(reinterpret_cast<uintptr_t>(g.stem_conv1.weight));
    mix(reinterpret_cast<uintptr_t>(g.stem_conv2.weight));
    mix(reinterpret_cast<uintptr_t>(g.tdnn_w));
    mix(reinterpret_cast<uintptr_t>(g.dense_w));
    mix(static_cast<uint64_t>(g.res2d_blocks.size()));
    mix(static_cast<uint64_t>(g.blocks.size()));
    for (const auto& blk : g.blocks) {
        mix(static_cast<uint64_t>(blk.layers.size()));
        mix(reinterpret_cast<uintptr_t>(blk.transit_w));
    }
    return h;
}

bool verify_weights_buffer(const MatchedConvTdnnPoolGraph& g, ggml_backend_buffer_t w_ggml_buf) {
    auto ok_t = [&](const ggml_tensor* t) { return !t || t->buffer == w_ggml_buf; };
    auto ok_bn = [&](const MatchedFrozenBn& bn) {
        return bn.mean && bn.var && ok_t(bn.mean) && ok_t(bn.var) && ok_t(bn.w) && ok_t(bn.b);
    };
    auto ok_c2 = [&](const MatchedBnConv2dOp& c) {
        return c.weight && ok_t(c.weight) && ok_bn(c.bn);
    };
    if (!ok_c2(g.stem_conv1) || !ok_c2(g.stem_conv2)) return false;
    for (const auto& rb : g.res2d_blocks) {
        if (!ok_c2(rb.conv1) || !ok_c2(rb.conv2)) return false;
        if (rb.has_shortcut && !ok_c2(rb.shortcut)) return false;
    }
    if (!g.tdnn_w || !ok_t(g.tdnn_w) || !ok_bn(g.tdnn_bn)) return false;
    for (const auto& blk : g.blocks) {
        if (!blk.transit_w || !ok_t(blk.transit_w) || !ok_bn(blk.transit_bn)) return false;
        for (const auto& ly : blk.layers) {
            if (!ok_bn(ly.nl1_bn) || !ok_bn(ly.nl2_bn)) return false;
            if (!ly.linear1_w || !ok_t(ly.linear1_w)) return false;
            if (!ly.local_w || !ok_t(ly.local_w)) return false;
            if (!ly.ctx1_w || !ok_t(ly.ctx1_w) || !ok_t(ly.ctx1_b)) return false;
            if (!ly.ctx2_w || !ok_t(ly.ctx2_w) || !ok_t(ly.ctx2_b)) return false;
        }
    }
    if (!ok_bn(g.out_bn) || !g.dense_w || !ok_t(g.dense_w) || !ok_bn(g.dense_bn)) return false;
    return true;
}

} // namespace

struct TdnnBackendState {
    static constexpr size_t kMaxShapePlans = 16;
    TdnnWeightSlab wslab;
    std::unordered_map<uint64_t, TdnnShapePlan> plans;
    std::deque<uint64_t> lru;
};

static TdnnBackendState& get_tdnn_state(BackendContext& ctx) {
    if (!ctx.tdnn_state_owner) {
        ctx.tdnn_state_owner = std::make_shared<TdnnBackendState>();
    }
    return *ctx.tdnn_state_owner;
}

ggml_status execute_matched_conv_tdnn_pool(BackendContext& ctx, const MatchedConvTdnnPoolGraph& g) {
    if (!g.input_tensor || !g.segfix_tensor || !g.output_tensor || g.blocks.empty()) {
        return GGML_STATUS_FAILED;
    }
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    ggml_backend_buffer_t w_ggml_buf = g.stem_conv1.weight ? g.stem_conv1.weight->buffer : nullptr;
    BufferContext* wbuf = find_buffer(w_ggml_buf);
    if (!wbuf || !verify_weights_buffer(g, w_ggml_buf)) return GGML_STATUS_FAILED;

    // Validate alignment constraints required by our BF16 GEMM / Conv1D primitives
    const uint32_t tdnn_in_c = g.fcm_out_h * g.fcm_out_c;
    if ((tdnn_in_c % 16u) != 0 || (g.tdnn_out_c % 16u) != 0 ||
        (g.pool_channels % 16u) != 0 || g.tdnn_pad_l != g.tdnn_pad_r) {
        return GGML_STATUS_FAILED;
    }
    for (const auto& blk : g.blocks) {
        if ((blk.out_channels % 16u) != 0) return GGML_STATUS_FAILED;
        for (const auto& ly : blk.layers) {
            if ((ly.in_channels % 16u) != 0 || (ly.bn_channels % 16u) != 0 ||
                (ly.ctx_channels % 16u) != 0 || (ly.growth_channels % 16u) != 0) {
                return GGML_STATUS_FAILED;
            }
        }
    }

    auto& ts = get_tdnn_state(ctx);
    const uint64_t wkey = compute_weight_key(wbuf, g);

    // 1. Pack & fold all static weights + BN params ONCE per model weight buffer
    if (!ts.wslab.ion.valid() || ts.wslab.weight_key != wkey) {
        ts.plans.clear();
        ts.lru.clear();
        TdnnWeightSlab ws;
        ws.weight_key = wkey;
        SlabBuilder sb;

        ws.stem_conv1 = pack_bn_conv2d(wbuf, g.stem_conv1, /*output_is_nchw=*/false,
                                       /*fuse_residual=*/false, /*act_after_res=*/false,
                                       DiffusionActKind::Relu, sb);
        ws.res2d.resize(g.res2d_blocks.size());
        for (size_t i = 0; i < g.res2d_blocks.size(); ++i) {
            const auto& rb = g.res2d_blocks[i];
            auto& pr = ws.res2d[i];
            pr.conv1 = pack_bn_conv2d(wbuf, rb.conv1, false, false, false, DiffusionActKind::Relu, sb);
            pr.conv2 = pack_bn_conv2d(wbuf, rb.conv2, false, /*fuse_residual=*/true,
                                      /*act_after_res=*/true, DiffusionActKind::Relu, sb);
            pr.has_shortcut = rb.has_shortcut;
            if (rb.has_shortcut) {
                pr.shortcut = pack_bn_conv2d(wbuf, rb.shortcut, false, false, false, DiffusionActKind::None, sb);
            }
        }
        ws.stem_conv2 = pack_bn_conv2d(wbuf, g.stem_conv2, /*output_is_nchw=*/true,
                                       false, false, DiffusionActKind::Relu, sb);

        // Initial TDNN Conv1D with folded BN1D
        ws.tdnn_k = static_cast<uint32_t>(g.tdnn_w->ne[0]);
        ws.tdnn_in_c = tdnn_in_c;
        ws.tdnn_out_c = g.tdnn_out_c;
        {
            auto w_f32 = read_weight_as_f32(wbuf, g.tdnn_w);
            std::vector<float> a, shift;
            compute_bn_affine(wbuf, g.tdnn_bn, a, shift);
            const size_t per_oc = static_cast<size_t>(ws.tdnn_in_c) * ws.tdnn_k;
            for (uint32_t oc = 0; oc < ws.tdnn_out_c; ++oc) {
                const float sc = a[oc];
                float* sl = w_f32.data() + static_cast<size_t>(oc) * per_oc;
                for (size_t i = 0; i < per_oc; ++i) sl[i] *= sc;
            }
            auto packed = pack_conv1d_weight_f32_to_bf16(
                w_f32.data(), ws.tdnn_k, ws.tdnn_in_c, ws.tdnn_out_c, ws.tdnn_in_c, ws.tdnn_out_c);
            ws.tdnn_w_off = sb.append_bf16(packed);
            ws.tdnn_b_off = sb.append_f32(shift, ws.tdnn_out_c);
        }

        // Dense Context-Gated TDNN Blocks
        ws.blocks.resize(g.blocks.size());
        for (size_t bi = 0; bi < g.blocks.size(); ++bi) {
            const auto& blk = g.blocks[bi];
            auto& pb = ws.blocks[bi];
            pb.layers.resize(blk.layers.size());
            pb.out_c = blk.out_channels;
            uint32_t cur_c = blk.layers.front().in_channels;
            for (size_t li = 0; li < blk.layers.size(); ++li) {
                const auto& ly = blk.layers[li];
                auto& pl = pb.layers[li];
                pl.in_c = ly.in_channels;
                pl.bn_c = ly.bn_channels;
                pl.ctx_c = ly.ctx_channels;
                pl.growth_c = ly.growth_channels;
                pl.local_k = static_cast<uint32_t>(ly.local_w->ne[0]);
                pl.local_pad = ly.local_pad;
                pl.local_dil = ly.local_dil;
                pl.seg_len = ly.seg_len;

                std::vector<float> a1, s1;
                compute_bn_affine(wbuf, ly.nl1_bn, a1, s1);
                pl.nl1_a_off = sb.append_f32(a1, pl.in_c);
                pl.nl1_shift_off = sb.append_f32(s1, pl.in_c);

                // Fold nl2_bn into linear1_w
                pl.lin1_w_off = pack_k1_linear(wbuf, ly.linear1_w, &ly.nl2_bn, nullptr,
                                               pl.in_c, pl.bn_c, pl.in_c, pl.bn_c,
                                               sb, &pl.lin1_b_off);

                // Local dilated Conv1D weight
                auto lw_f32 = read_weight_as_f32(wbuf, ly.local_w);
                auto lw_bf = pack_conv1d_weight_f32_to_bf16(
                    lw_f32.data(), pl.local_k, pl.bn_c, pl.growth_c, pl.bn_c, pl.growth_c);
                pl.local_w_off = sb.append_bf16(lw_bf);

                // Context MLP weights (k=1) + biases
                pl.ctx1_w_off = pack_k1_linear(wbuf, ly.ctx1_w, nullptr, ly.ctx1_b,
                                               pl.bn_c, pl.ctx_c, pl.bn_c, pl.ctx_c,
                                               sb, &pl.ctx1_b_off);
                pl.ctx2_w_off = pack_k1_linear(wbuf, ly.ctx2_w, nullptr, ly.ctx2_b,
                                               pl.ctx_c, pl.growth_c, pl.ctx_c, pl.growth_c,
                                               sb, &pl.ctx2_b_off);
                cur_c += pl.growth_c;
            }
            pb.total_c = cur_c;

            std::vector<float> ta, ts_sh;
            compute_bn_affine(wbuf, blk.transit_bn, ta, ts_sh);
            pb.transit_a_off = sb.append_f32(ta, pb.total_c);
            pb.transit_shift_off = sb.append_f32(ts_sh, pb.total_c);
            pb.transit_w_off = pack_k1_linear(wbuf, blk.transit_w, nullptr, nullptr,
                                              pb.total_c, pb.out_c, pb.total_c, pb.out_c,
                                              sb, nullptr);
        }

        // Output BN + Dense Linear (with folded dense_bn)
        {
            std::vector<float> oa, os;
            compute_bn_affine(wbuf, g.out_bn, oa, os);
            ws.out_bn_a_off = sb.append_f32(oa, g.pool_channels);
            ws.out_bn_shift_off = sb.append_f32(os, g.pool_channels);
        }
        ws.dense_in_c = g.pool_channels * 2u;
        ws.dense_out_c_pad = align_up(g.out_dim, 16u);
        ws.dense_w_off = pack_k1_linear(wbuf, g.dense_w, &g.dense_bn, nullptr,
                                        ws.dense_in_c, g.out_dim, ws.dense_in_c, ws.dense_out_c_pad,
                                        sb, &ws.dense_b_off);

        const size_t slab_bytes = align_up_sz(std::max<size_t>(sb.buf.size(), 4096u), 4096u);
        ws.ion = rt->alloc_ion(slab_bytes);
        ws.ion.upload(sb.buf.data(), sb.buf.size(), 0);
        ts.wslab = std::move(ws);
    }

    // 2. Lookup or compile shape-specific StaticProgram (1 launch normally; auto-chunked if >400k cmds)
    const uint64_t pkey = g.structural_hash ^
                          (static_cast<uint64_t>(rt->num_cores()) << 56) ^
                          (static_cast<uint64_t>(rt->core_start()) << 48);
    auto pit = ts.plans.find(pkey);
    if (pit == ts.plans.end()) {
        if (ts.plans.size() >= TdnnBackendState::kMaxShapePlans && !ts.lru.empty()) {
            ts.plans.erase(ts.lru.front());
            ts.lru.pop_front();
        }

        const auto& ws = ts.wslab;
        TdnnShapePlan plan;
        plan.plan_key = pkey;
        plan.T = g.T;
        plan.F = g.F;
        plan.T1 = g.T1;
        plan.S = g.S;
        plan.seg_len = g.seg_len;
        plan.out_dim = g.out_dim;

        // Compute exact FCM 2D spatial sizes and peak scratch requirements
        uint32_t fcm_h = g.F;
        uint32_t fcm_w = g.T;
        uint64_t max_fcm_elems = static_cast<uint64_t>(fcm_h) * fcm_w;
        uint64_t max_im2col_bytes = 0;
        uint64_t max_nhwc_out_bytes = 0;

        auto probe_c2 = [&](const PackedConv2dEntry& e, uint32_t ih, uint32_t iw,
                            uint32_t& oh, uint32_t& ow) {
            Conv2dConfig cc = e.cfg;
            cc.IH = ih;
            cc.IW = iw;
            auto sp = plan_conv2d_scratch(cc);
            oh = sp.OH;
            ow = sp.OW;
            max_fcm_elems = std::max(max_fcm_elems, static_cast<uint64_t>(oh) * ow * cc.OC);
            max_im2col_bytes = std::max(max_im2col_bytes, sp.im2col_bytes);
            max_nhwc_out_bytes = std::max(max_nhwc_out_bytes, sp.nhwc_out_bytes);
        };

        uint32_t h_cur = fcm_h, w_cur = fcm_w;
        probe_c2(ws.stem_conv1, h_cur, w_cur, h_cur, w_cur);
        for (const auto& rb : ws.res2d) {
            uint32_t h1 = 0, w1 = 0, h2 = 0, w2 = 0;
            probe_c2(rb.conv1, h_cur, w_cur, h1, w1);
            probe_c2(rb.conv2, h1, w1, h2, w2);
            if (rb.has_shortcut) {
                uint32_t hs = 0, ws_o = 0;
                probe_c2(rb.shortcut, h_cur, w_cur, hs, ws_o);
            }
            h_cur = h2;
            w_cur = w2;
        }
        probe_c2(ws.stem_conv2, h_cur, w_cur, h_cur, w_cur);

        uint32_t max_blk_total_c = 0;
        uint32_t max_blk_out_c = ws.tdnn_out_c;
        uint32_t max_bn_c = 0;
        uint32_t max_ctx_c = 0;
        uint32_t max_growth_c = 0;
        uint32_t max_local_lpad = 0;
        for (const auto& blk : ws.blocks) {
            max_blk_total_c = std::max(max_blk_total_c, blk.total_c);
            max_blk_out_c = std::max(max_blk_out_c, blk.out_c);
            for (const auto& ly : blk.layers) {
                max_bn_c = std::max(max_bn_c, ly.bn_c);
                max_ctx_c = std::max(max_ctx_c, ly.ctx_c);
                max_growth_c = std::max(max_growth_c, ly.growth_c);
                uint32_t lo = 0, pr = 0, lp = 0;
                plan_conv1d_input_padding(g.T1, ly.local_k, 1u, ly.local_pad, ly.local_dil, lo, pr, lp);
                max_local_lpad = std::max(max_local_lpad, lp);
            }
        }
        uint32_t tdnn_lo = 0, tdnn_pr = 0, tdnn_lpad = 0;
        plan_conv1d_input_padding(g.T, ws.tdnn_k, g.tdnn_stride, g.tdnn_pad_l, 1u,
                                  tdnn_lo, tdnn_pr, tdnn_lpad);

        uint64_t act_cur = 0;
        auto alloc_bf16 = [&](uint64_t elems) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(elems * 2ULL, 4096ULL)), 4096u);
            return off;
        };
        auto alloc_bytes = [&](uint64_t bytes) {
            uint64_t off = act_cur;
            act_cur += align_up_sz(static_cast<size_t>(std::max<uint64_t>(bytes, 4096ULL)), 4096u);
            return off;
        };

        const uint64_t off_fcm_a = alloc_bf16(max_fcm_elems);
        const uint64_t off_fcm_b = alloc_bf16(max_fcm_elems);
        const uint64_t off_fcm_tmp = alloc_bf16(max_fcm_elems);
        const uint64_t off_fcm_sc = alloc_bf16(max_fcm_elems);
        const uint64_t off_fcm_im2col = alloc_bytes(max_im2col_bytes);
        const uint64_t off_fcm_nhwc_out = max_nhwc_out_bytes > 0 ? alloc_bytes(max_nhwc_out_bytes) : 0ULL;
        const uint64_t off_tdnn_in = alloc_bf16(static_cast<uint64_t>(tdnn_lpad) * ws.tdnn_in_c);
        const uint64_t off_blk_in = alloc_bf16(static_cast<uint64_t>(g.T1) * max_blk_out_c);
        const uint64_t off_dense_buf = alloc_bf16(static_cast<uint64_t>(g.T1) * max_blk_total_c);
        const uint64_t off_x_act = alloc_bf16(static_cast<uint64_t>(g.T1) * max_blk_total_c);
        const uint64_t off_h_pad = alloc_bf16(static_cast<uint64_t>(max_local_lpad) * max_bn_c);
        const uint64_t off_y_local = alloc_bf16(static_cast<uint64_t>(g.T1) * max_growth_c);
        const uint64_t off_ctx_seg = alloc_bf16(static_cast<uint64_t>(g.S) * max_bn_c);
        const uint64_t off_ctx_mid = alloc_bf16(static_cast<uint64_t>(g.S) * max_ctx_c);
        const uint64_t off_ctx_gate = alloc_bf16(static_cast<uint64_t>(g.S) * max_growth_c);
        const uint64_t off_stats = alloc_bf16(ws.dense_in_c);
        const uint64_t off_emb_out = alloc_bf16(ws.dense_out_c_pad);

        plan.off_in = off_fcm_a;
        plan.off_out = off_emb_out;
        plan.act_ion = rt->alloc_ion(static_cast<size_t>(act_cur));

        constexpr uint32_t kMaxChunkCmds = 400000u;
        MultiCoreCmdBuffer cmd(rt->topology());
        cmd.emit_all_cores_barrier(0x18);
        auto flush_chunk = [&]() {
            cmd.finalize();
            plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
            cmd = MultiCoreCmdBuffer(rt->topology());
            cmd.emit_all_cores_barrier(0x18);
        };
        auto check_chunk = [&]() {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxChunkCmds ||
                    cmd.core(c).gdma_cmd_count() >= kMaxChunkCmds) {
                    flush_chunk();
                    break;
                }
            }
        };

        auto emit_c2 = [&](const PackedConv2dEntry& e, uint32_t ih, uint32_t iw,
                           uint64_t in_off, uint64_t out_off, uint64_t res_off,
                           uint32_t& oh, uint32_t& ow) {
            Conv2dConfig cc = e.cfg;
            cc.IH = ih;
            cc.IW = iw;
            cc.tag_in = kTagActNeuron;
            cc.tag_out = kTagActNeuron;
            cc.tag_scratch = kTagActNeuron;
            cc.tag_residual = kTagActNeuron;
            cc.tag_weight = kTagTdnnWeights;
            cc.tag_bias = kTagTdnnWeights;
            cc.offset_in = in_off;
            cc.offset_out = out_off;
            cc.offset_im2col = off_fcm_im2col;
            cc.offset_nhwc_out = off_fcm_nhwc_out;
            cc.offset_residual = res_off;
            cc.offset_weight = e.w_off;
            cc.offset_bias = e.b_off;
            cc.emit_end_barrier = true;
            cc.barrier_msg_id = 0x18;
            const auto sp = plan_conv2d_scratch(cc);
            oh = sp.OH;
            ow = sp.OW;
            emit_conv2d_4core(cmd, cc);
        };

        // Stage 1: FCM 2D-BN-ResNet Frontend
        h_cur = g.F;
        w_cur = g.T;
        uint64_t cur_fcm = off_fcm_b;
        uint64_t alt_fcm = off_fcm_a;
        emit_c2(ws.stem_conv1, h_cur, w_cur, off_fcm_a, cur_fcm, 0ULL, h_cur, w_cur);
        for (const auto& rb : ws.res2d) {
            uint32_t h1 = 0, w1 = 0, h2 = 0, w2 = 0;
            emit_c2(rb.conv1, h_cur, w_cur, cur_fcm, off_fcm_tmp, 0ULL, h1, w1);
            uint64_t res_off = cur_fcm;
            if (rb.has_shortcut) {
                uint32_t hs = 0, ws_o = 0;
                emit_c2(rb.shortcut, h_cur, w_cur, cur_fcm, off_fcm_sc, 0ULL, hs, ws_o);
                res_off = off_fcm_sc;
            }
            emit_c2(rb.conv2, h1, w1, off_fcm_tmp, alt_fcm, res_off, h2, w2);
            h_cur = h2;
            w_cur = w2;
            std::swap(cur_fcm, alt_fcm);
            check_chunk();
        }
        // Final stem conv2 -> NCHW [1, 32, 10, T] -> layout transform to [T, 320] inside off_tdnn_in + pad
        emit_c2(ws.stem_conv2, h_cur, w_cur, cur_fcm, alt_fcm, 0ULL, h_cur, w_cur);
        {
            LayoutTransform2dConfig lt;
            lt.N = 1;
            lt.C = ws.tdnn_in_c;
            lt.C_padded = ws.tdnn_in_c;
            lt.H = 1;
            lt.W = g.T;
            lt.nchw_to_nhwc = true;
            lt.tag_in = kTagActNeuron;
            lt.offset_in = alt_fcm;
            lt.tag_out = kTagActNeuron;
            lt.offset_out = off_tdnn_in + static_cast<uint64_t>(g.tdnn_pad_l) * ws.tdnn_in_c * 2ULL;
            lt.emit_end_barrier = true;
            lt.barrier_msg_id = 0x18;
            emit_layout_transform_2d_4core(cmd, lt);
        }

        // Stage 2: Initial Strided TDNN Conv1D + Folded BN1D + ReLU
        {
            Conv1dConfig cc;
            cc.L_in = g.T;
            cc.C_in = ws.tdnn_in_c;
            cc.C_out = ws.tdnn_out_c;
            cc.kernel_size = ws.tdnn_k;
            cc.stride = g.tdnn_stride;
            cc.padding = g.tdnn_pad_l;
            cc.dilation = 1;
            cc.tag_input = kTagActNeuron;
            cc.offset_input = off_tdnn_in;
            cc.tag_output = kTagActNeuron;
            cc.offset_output = off_blk_in;
            cc.tag_weight = kTagTdnnWeights;
            cc.offset_weight = ws.tdnn_w_off;
            cc.has_bias = true;
            cc.tag_bias = kTagTdnnWeights;
            cc.offset_bias = ws.tdnn_b_off;
            cc.post_act = MatMulPostAct::Relu;
            cc.auto_zero_pad_rows = true;
            cc.emit_barriers = false;
            emit_conv1d_4core(cmd, cc);
            cmd.emit_all_cores_barrier(0x18);
        }

        // Stage 3: Dense Context-Gated TDNN Blocks
        for (size_t bi = 0; bi < ws.blocks.size(); ++bi) {
            const auto& blk = ws.blocks[bi];
            const uint32_t c_init = blk.layers.front().in_c;
            emit_strided_row_copy_4core(cmd, g.T1, c_init, blk.total_c,
                                        kTagActNeuron, off_blk_in,
                                        kTagActNeuron, off_dense_buf, 0x18);

            uint32_t cur_c = c_init;
            for (const auto& ly : blk.layers) {
                // 3a. nl1_bn + ReLU: dense_buf[:, 0..cur_c) -> x_act[T1, cur_c]
                {
                    ChannelAffineActConfig ca;
                    ca.T = g.T1;
                    ca.C = cur_c;
                    ca.in_row_stride = blk.total_c;
                    ca.out_row_stride = cur_c;
                    ca.act = TdnnActKind::Relu;
                    ca.tag_in = kTagActNeuron;
                    ca.offset_in = off_dense_buf;
                    ca.tag_out = kTagActNeuron;
                    ca.offset_out = off_x_act;
                    ca.tag_params = kTagTdnnWeights;
                    ca.offset_scale = ly.nl1_a_off;
                    ca.offset_shift = ly.nl1_shift_off;
                    ca.emit_end_barrier = true;
                    ca.barrier_msg_id = 0x18;
                    emit_channel_affine_act_4core(cmd, ca);
                }

                // 3b. linear1 (k=1) + folded nl2_bn + ReLU -> off_h_pad + local_pad * bn_c * 2
                const uint64_t h_data_off = off_h_pad + static_cast<uint64_t>(ly.local_pad) * ly.bn_c * 2ULL;
                {
                    Bf16MatMulConfig mm;
                    mm.M = g.T1;
                    mm.K = cur_c;
                    mm.N = ly.bn_c;
                    mm.tag_input = kTagActNeuron;
                    mm.offset_input = off_x_act;
                    mm.tag_output = kTagActNeuron;
                    mm.offset_output = h_data_off;
                    mm.tag_weight = kTagTdnnWeights;
                    mm.offset_weight = ly.lin1_w_off;
                    mm.has_bias = true;
                    mm.tag_bias = kTagTdnnWeights;
                    mm.offset_bias = ly.lin1_b_off;
                    mm.post_act = MatMulPostAct::Relu;
                    mm.emit_barriers = false;
                    emit_bf16_matmul_4core(cmd, mm);
                    cmd.emit_all_cores_barrier(0x18);
                }

                // 3c. Local dilated Conv1D: off_h_pad -> off_y_local [T1, growth_c]
                {
                    Conv1dConfig cc;
                    cc.L_in = g.T1;
                    cc.C_in = ly.bn_c;
                    cc.C_out = ly.growth_c;
                    cc.kernel_size = ly.local_k;
                    cc.stride = 1;
                    cc.padding = ly.local_pad;
                    cc.dilation = ly.local_dil;
                    cc.tag_input = kTagActNeuron;
                    cc.offset_input = off_h_pad;
                    cc.tag_output = kTagActNeuron;
                    cc.offset_output = off_y_local;
                    cc.tag_weight = kTagTdnnWeights;
                    cc.offset_weight = ly.local_w_off;
                    cc.has_bias = false;
                    cc.post_act = MatMulPostAct::None;
                    cc.auto_zero_pad_rows = true;
                    cc.emit_barriers = false;
                    emit_conv1d_4core(cmd, cc);
                    cmd.emit_all_cores_barrier(0x18);
                }

                // 3d. Context Pooling: gmean + seg_mean -> off_ctx_seg [S, bn_c]
                {
                    SegmentContextPoolConfig sp;
                    sp.T = g.T1;
                    sp.C = ly.bn_c;
                    sp.seg_len = ly.seg_len;
                    sp.tag_in = kTagActNeuron;
                    sp.offset_in = h_data_off;
                    sp.tag_out = kTagActNeuron;
                    sp.offset_out = off_ctx_seg;
                    sp.emit_end_barrier = true;
                    sp.barrier_msg_id = 0x18;
                    emit_segment_context_pool_4core(cmd, sp);
                }

                // 3e. ctx1 [S, bn_c] -> [S, ctx_c] + bias + ReLU
                {
                    Bf16MatMulConfig mm;
                    mm.M = g.S;
                    mm.K = ly.bn_c;
                    mm.N = ly.ctx_c;
                    mm.tag_input = kTagActNeuron;
                    mm.offset_input = off_ctx_seg;
                    mm.tag_output = kTagActNeuron;
                    mm.offset_output = off_ctx_mid;
                    mm.tag_weight = kTagTdnnWeights;
                    mm.offset_weight = ly.ctx1_w_off;
                    mm.has_bias = true;
                    mm.tag_bias = kTagTdnnWeights;
                    mm.offset_bias = ly.ctx1_b_off;
                    mm.post_act = MatMulPostAct::Relu;
                    mm.emit_barriers = false;
                    emit_bf16_matmul_4core(cmd, mm);
                    cmd.emit_all_cores_barrier(0x18);
                }

                // 3f. ctx2 [S, ctx_c] -> [S, growth_c] + bias + Sigmoid
                {
                    Bf16MatMulConfig mm;
                    mm.M = g.S;
                    mm.K = ly.ctx_c;
                    mm.N = ly.growth_c;
                    mm.tag_input = kTagActNeuron;
                    mm.offset_input = off_ctx_mid;
                    mm.tag_output = kTagActNeuron;
                    mm.offset_output = off_ctx_gate;
                    mm.tag_weight = kTagTdnnWeights;
                    mm.offset_weight = ly.ctx2_w_off;
                    mm.has_bias = true;
                    mm.tag_bias = kTagTdnnWeights;
                    mm.offset_bias = ly.ctx2_b_off;
                    mm.post_act = MatMulPostAct::Sigmoid;
                    mm.emit_barriers = false;
                    emit_bf16_matmul_4core(cmd, mm);
                    cmd.emit_all_cores_barrier(0x18);
                }

                // 3g. Fused gated multiply + strided DenseNet write into dense_buf[:, cur_c..+growth_c)
                {
                    GatedMulSegWriteConfig gm;
                    gm.T = g.T1;
                    gm.C = ly.growth_c;
                    gm.seg_len = ly.seg_len;
                    gm.dst_row_stride = blk.total_c;
                    gm.dst_col_offset = cur_c;
                    gm.tag_y = kTagActNeuron;
                    gm.offset_y = off_y_local;
                    gm.tag_m_seg = kTagActNeuron;
                    gm.offset_m_seg = off_ctx_gate;
                    gm.tag_dst = kTagActNeuron;
                    gm.offset_dst = off_dense_buf;
                    gm.emit_end_barrier = true;
                    gm.barrier_msg_id = 0x18;
                    emit_gated_mul_seg_write_4core(cmd, gm);
                }

                cur_c += ly.growth_c;
                check_chunk();
            }

            // Transition: transit_bn + ReLU -> transit_w [T1, total_c] -> [T1, out_c]
            {
                ChannelAffineActConfig ca;
                ca.T = g.T1;
                ca.C = blk.total_c;
                ca.in_row_stride = blk.total_c;
                ca.out_row_stride = blk.total_c;
                ca.act = TdnnActKind::Relu;
                ca.tag_in = kTagActNeuron;
                ca.offset_in = off_dense_buf;
                ca.tag_out = kTagActNeuron;
                ca.offset_out = off_x_act;
                ca.tag_params = kTagTdnnWeights;
                ca.offset_scale = blk.transit_a_off;
                ca.offset_shift = blk.transit_shift_off;
                ca.emit_end_barrier = true;
                ca.barrier_msg_id = 0x18;
                emit_channel_affine_act_4core(cmd, ca);

                Bf16MatMulConfig mm;
                mm.M = g.T1;
                mm.K = blk.total_c;
                mm.N = blk.out_c;
                mm.tag_input = kTagActNeuron;
                mm.offset_input = off_x_act;
                mm.tag_output = kTagActNeuron;
                mm.offset_output = off_blk_in;
                mm.tag_weight = kTagTdnnWeights;
                mm.offset_weight = blk.transit_w_off;
                mm.has_bias = false;
                mm.post_act = MatMulPostAct::None;
                mm.emit_barriers = false;
                emit_bf16_matmul_4core(cmd, mm);
                cmd.emit_all_cores_barrier(0x18);
                check_chunk();
            }
        }

        // Stage 4: out_bn + ReLU -> StatsPool (mean + std) -> Dense + folded dense_bn
        {
            ChannelAffineActConfig ca;
            ca.T = g.T1;
            ca.C = g.pool_channels;
            ca.in_row_stride = g.pool_channels;
            ca.out_row_stride = g.pool_channels;
            ca.act = TdnnActKind::Relu;
            ca.tag_in = kTagActNeuron;
            ca.offset_in = off_blk_in;
            ca.tag_out = kTagActNeuron;
            ca.offset_out = off_x_act;
            ca.tag_params = kTagTdnnWeights;
            ca.offset_scale = ws.out_bn_a_off;
            ca.offset_shift = ws.out_bn_shift_off;
            ca.emit_end_barrier = true;
            ca.barrier_msg_id = 0x18;
            emit_channel_affine_act_4core(cmd, ca);

            StatsPoolConfig sp;
            sp.T = g.T1;
            sp.C = g.pool_channels;
            sp.unbiased = g.unbiased_std;
            sp.tag_in = kTagActNeuron;
            sp.offset_in = off_x_act;
            sp.tag_out = kTagActNeuron;
            sp.offset_out = off_stats;
            sp.emit_end_barrier = true;
            sp.barrier_msg_id = 0x18;
            emit_stats_pool_4core(cmd, sp);

            Bf16MatMulConfig mm;
            mm.M = 1;
            mm.K = ws.dense_in_c;
            mm.N = ws.dense_out_c_pad;
            mm.tag_input = kTagActNeuron;
            mm.offset_input = off_stats;
            mm.tag_output = kTagActNeuron;
            mm.offset_output = off_emb_out;
            mm.tag_weight = kTagTdnnWeights;
            mm.offset_weight = ws.dense_w_off;
            mm.has_bias = true;
            mm.tag_bias = kTagTdnnWeights;
            mm.offset_bias = ws.dense_b_off;
            mm.post_act = MatMulPostAct::None;
            mm.emit_barriers = false;
            emit_bf16_matmul_4core(cmd, mm);
            cmd.emit_all_cores_barrier(0x18);
        }

        cmd.finalize();
        plan.progs.push_back(detail::StaticProgram::upload(*rt, cmd, ctx.opt_mmap_ion));
        ts.lru.push_back(pkey);
        pit = ts.plans.emplace(pkey, std::move(plan)).first;
    }

    auto& plan = pit->second;

    // Verify runtime segfix matches standard ceil-mode segment average rescaling
    {
        std::vector<float> segfix = fetch_tensor_as_f32_flat(g.segfix_tensor);
        if (segfix.size() != plan.S) return GGML_STATUS_FAILED;
        const uint32_t last_len = plan.T1 - (plan.S - 1u) * plan.seg_len;
        const float expected_last = static_cast<float>(plan.seg_len) / static_cast<float>(last_len);
        for (uint32_t s = 0; s + 1u < plan.S; ++s) {
            if (std::fabs(segfix[s] - 1.0f) > 1e-4f) return GGML_STATUS_FAILED;
        }
        if (std::fabs(segfix[plan.S - 1u] - expected_last) > 1e-4f) return GGML_STATUS_FAILED;
    }

    // Upload input fbank [F, T] -> BF16 (already [1, H=F, W=T, C=1] order!)
    {
        std::vector<float> inp_f32 = fetch_tensor_as_f32_flat(g.input_tensor);
        std::vector<uint16_t> inp_bf16(inp_f32.size());
        f32_to_bf16_vec(inp_f32.data(), inp_bf16.data(), inp_f32.size());
        plan.act_ion.upload(inp_bf16.data(), inp_bf16.size() * sizeof(uint16_t), plan.off_in);
    }

    {
        AsyncScopeGuard async_guard(*rt);
        MultiFullnetRequest& req = ctx.launch_req;
        for (size_t pi = 0; pi < plan.progs.size(); ++pi) {
            req.reset_keep_capacity();
            req.inputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            req.inputs.push_back({ts.wslab.ion.device_addr(), make_tagged_addr(kTagTdnnWeights, 0), 0});
            req.outputs.push_back({plan.act_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
            plan.progs[pi].fill_request(req);
            if (pi + 1u < plan.progs.size()) {
                rt->launch_async(req);
            } else {
                rt->launch_sync(req);
            }
            ctx.stats.multi_fullnet_launches++;
        }
        rt->sync_if_inflight();
        async_guard.dismiss();
    }

    std::vector<uint16_t> out_bf16(plan.out_dim);
    plan.act_ion.download(out_bf16.data(), out_bf16.size() * sizeof(uint16_t), plan.off_out);
    std::vector<float> out_f32(plan.out_dim);
    bf16_to_f32_vec(out_bf16.data(), out_f32.data(), plan.out_dim);
    store_f32_to_tensor(g.output_tensor, out_f32);

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
