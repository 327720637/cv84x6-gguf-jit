#include "bidir.hpp"
#include "bidir_request.hpp"
#include "bidir_linear.hpp"
#include "conversion.hpp"
#include "workers.hpp"
#include "embedding_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cv84x6::backend {

namespace {

// Unwrap same-shape CPY/CONT/VIEW/RESHAPE chains on a mask tensor so we read
// the initialized leaf (e.g. host F32 causal mask) instead of an unexecuted
// F16 CPY node inside the fused encoder subgraph.
const ggml_tensor* resolve_bidir_mask_source(const ggml_tensor* m) {
    int guard = 0;
    while (m && guard++ < 8) {
        if ((m->op == GGML_OP_CPY || m->op == GGML_OP_CONT ||
             m->op == GGML_OP_VIEW || m->op == GGML_OP_RESHAPE) &&
            m->src[0] && ggml_are_same_shape(m, m->src[0]) &&
            (m->src[0]->type == GGML_TYPE_F32 || m->src[0]->type == GGML_TYPE_F16)) {
            m = m->src[0];
        } else {
            break;
        }
    }
    return m;
}

// Convert GGML F16/F32 bidirectional attention mask [mask_cols, S] or per-head [mask_cols, S, n_heads]
// into CV84X6 F32 [mask_heads, S, kv_bucket]
void fill_bidir_mask_f32_from_ggml(const ggml_tensor* kq_mask, uint32_t S, uint32_t kv_bucket,
                                   uint32_t mask_heads, std::vector<float>& out_mask) {
    const uint32_t planes = std::max<uint32_t>(1u, mask_heads);
    out_mask.assign(static_cast<size_t>(planes) * S * kv_bucket, -1e9f);
    kq_mask = resolve_bidir_mask_source(kq_mask);
    if (!kq_mask) {
        for (uint32_t h = 0; h < planes; ++h) {
            for (uint32_t i = 0; i < S; ++i) {
                for (uint32_t j = 0; j < S; ++j) {
                    out_mask[(static_cast<size_t>(h) * S + i) * kv_bucket + j] = 0.0f;
                }
            }
        }
        return;
    }

    const uint32_t mask_cols = static_cast<uint32_t>(kq_mask->ne[0]);
    const uint32_t mask_rows = static_cast<uint32_t>(kq_mask->ne[1]);
    const uint32_t src_planes = std::max<uint32_t>(1u, static_cast<uint32_t>(kq_mask->ne[2]));
    const uint32_t copy_rows = std::min(S, mask_rows);
    const uint32_t copy_cols = std::min(S, mask_cols);
    const uint32_t copy_planes = std::min(planes, src_planes);

    if (kq_mask->type == GGML_TYPE_F16) {
        std::vector<uint16_t> raw(static_cast<size_t>(copy_planes) * mask_rows * mask_cols);
        read_tensor_to_host(kq_mask, raw.data(), raw.size() * sizeof(uint16_t));
        for (uint32_t h = 0; h < planes; ++h) {
            const uint32_t sh = (src_planes > 1u) ? std::min(h, copy_planes - 1u) : 0u;
            for (uint32_t i = 0; i < copy_rows; ++i) {
                const uint16_t* src_row = raw.data() + (static_cast<size_t>(sh) * mask_rows + i) * mask_cols;
                float* dst_row = out_mask.data() + (static_cast<size_t>(h) * S + i) * kv_bucket;
                for (uint32_t j = 0; j < copy_cols; ++j) {
                    float v = f16_to_f32(src_row[j]);
                    dst_row[j] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
                }
            }
        }
    } else if (kq_mask->type == GGML_TYPE_F32) {
        std::vector<float> raw(static_cast<size_t>(copy_planes) * mask_rows * mask_cols);
        read_tensor_to_host(kq_mask, raw.data(), raw.size() * sizeof(float));
        for (uint32_t h = 0; h < planes; ++h) {
            const uint32_t sh = (src_planes > 1u) ? std::min(h, copy_planes - 1u) : 0u;
            for (uint32_t i = 0; i < copy_rows; ++i) {
                const float* src_row = raw.data() + (static_cast<size_t>(sh) * mask_rows + i) * mask_cols;
                float* dst_row = out_mask.data() + (static_cast<size_t>(h) * S + i) * kv_bucket;
                for (uint32_t j = 0; j < copy_cols; ++j) {
                    float v = src_row[j];
                    dst_row[j] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
                }
            }
        }
    }
}

// Helper: emit a single linear projection (DQ2 quantized or BF16/F16) + optional F32 bias

// Helper: dequantize a leaf tensor (host or device) into F32 vector for tiny prologue/head ops
bool read_tensor_as_f32_host(const ggml_tensor* t, std::vector<float>& out) {
    if (!t) return false;
    const size_t ne = static_cast<size_t>(ggml_nelements(t));
    out.resize(ne);
    if (t->type == GGML_TYPE_F32) {
        return read_tensor_to_host(t, out.data(), ne * sizeof(float));
    }
    if (t->type == GGML_TYPE_F16) {
        std::vector<uint16_t> raw(ne);
        if (!read_tensor_to_host(t, raw.data(), ne * sizeof(uint16_t))) return false;
        for (size_t i = 0; i < ne; ++i) out[i] = f16_to_f32(raw[i]);
        return true;
    }
    if (t->type == GGML_TYPE_BF16) {
        std::vector<uint16_t> raw(ne);
        if (!read_tensor_to_host(t, raw.data(), ne * sizeof(uint16_t))) return false;
        bf16_to_f32_vec(raw.data(), out.data(), ne);
        return true;
    }
    // Quantized tiny rank/cls weight: read raw bytes and dequantize row-by-row via gguf.hpp helpers
    GgmlType gt{};
    if (!map_ggml_embd_type(t->type, gt)) return false;
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> raw(nbytes);
    if (!read_tensor_to_host(t, raw.data(), nbytes)) return false;
    const uint32_t ncols = static_cast<uint32_t>(t->ne[0]);
    const uint32_t nrows = static_cast<uint32_t>(ggml_nrows(t));
    std::vector<int32_t> iota(nrows);
    for (uint32_t r = 0; r < nrows; ++r) iota[r] = static_cast<int32_t>(r);
    std::vector<uint16_t> bf(static_cast<size_t>(nrows) * ncols);
    detail::gather_embedding_rows(g_thread_pool(), raw.data(), nrows, t->nb[1], gt,
                                  iota.data(), nrows, ncols, 1.0f, bf.data(), false);
    bf16_to_f32_vec(bf.data(), out.data(), bf.size());
    return true;
}

} // namespace

ggml_status execute_matched_bidir_encoder_graph(BackendContext& ctx, const MatchedBidirEncoderGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    BidirRequest request{ctx, g, rt};
    if (!request.collect_weight_buffers()) return GGML_STATUS_FAILED;
    request.discover_domains();
    const auto* plan = request.lookup_plan();
    if (!plan || !request.stage_input(*plan)) return GGML_STATUS_FAILED;
    return request.run(*plan);
}

bool BidirRequest::collect_weight_buffers() {
    weight_bufs.clear();
    uint64_t h = 0xB1D1B0F0ULL;
    auto reg = [&](const ggml_tensor* t, bool required) -> bool {
        if (!t) return !required;
        if (!t->buffer || ggml_backend_buffer_is_host(t->buffer)) return false;
        for (size_t i = 0; i < weight_bufs.size(); ++i) {
            if (weight_bufs[i].handle == t->buffer) {
                h = bidir_hash_mix(h, (static_cast<uint64_t>(i) << 48) ^ weight_bufs[i].buf->offset_of(t));
                return true;
            }
        }
        BufferContext* bctx = find_buffer(t->buffer);
        if (!bctx) return false;
        const uint32_t idx = static_cast<uint32_t>(weight_bufs.size());
        const uint8_t tag = (idx < kWeightTags.size()) ? kWeightTags[idx] : kTagLayerWeights;
        weight_bufs.push_back(BidirWeightSlot{t->buffer, bctx, tag});
        h = bidir_hash_mix(h, (static_cast<uint64_t>(idx) << 48) ^ bctx->offset_of(t));
        return true;
    };

    if (g.has_fused_prologue && g.tok_norm_kind != BidirNormKind::None) {
        if (!reg(g.tok_norm_w, false) || !reg(g.tok_norm_b, false)) return false;
    }
    for (const auto& l : g.layers) {
        if (!reg(l.wo, true) || !reg(l.wo_b, false) ||
            !reg(l.ffn_down_w, true) || !reg(l.ffn_down_b, false)) {
            return false;
        }
        if (l.wqkv) {
            if (!reg(l.wqkv, true) || !reg(l.wqkv_b, false)) return false;
        } else {
            if (!reg(l.wq, true) || !reg(l.wq_b, false) ||
                !reg(l.wk, true) || !reg(l.wk_b, false) ||
                !reg(l.wv, true) || !reg(l.wv_b, false)) {
                return false;
            }
        }
        if (l.ffn_kind == BidirFfnKind::Glu) {
            if (!reg(l.ffn_gate_w, true) || !reg(l.ffn_gate_b, false) ||
                !reg(l.ffn_up_w, true) || !reg(l.ffn_up_b, false)) {
                return false;
            }
        } else {
            if (!reg(l.ffn_up_w, true) || !reg(l.ffn_up_b, false)) return false;
        }
        if (l.attn_pre_norm_kind != BidirNormKind::None &&
            (!reg(l.attn_pre_norm_w, false) || !reg(l.attn_pre_norm_b, false))) {
            return false;
        }
        if (l.attn_post_norm_kind != BidirNormKind::None &&
            (!reg(l.attn_post_norm_w, false) || !reg(l.attn_post_norm_b, false))) {
            return false;
        }
        if (l.ffn_pre_norm_kind != BidirNormKind::None &&
            (!reg(l.ffn_pre_norm_w, false) || !reg(l.ffn_pre_norm_b, false))) {
            return false;
        }
        if (l.ffn_post_norm_kind != BidirNormKind::None &&
            (!reg(l.ffn_post_norm_w, false) || !reg(l.ffn_post_norm_b, false))) {
            return false;
        }
        if (l.qk_norm_kind != BidirNormKind::None) {
            if (!reg(l.q_norm_w, true) || !reg(l.k_norm_w, true) ||
                !reg(l.q_norm_b, false) || !reg(l.k_norm_b, false)) {
                return false;
            }
            BufferContext *qb = nullptr, *kb = nullptr;
            uint32_t qi = 0, ki = 0;
            if (!resolve_weight_buffer(l.q_norm_w, qb, qi) ||
                !resolve_weight_buffer(l.k_norm_w, kb, ki) || qi != ki) {
                return false;
            }
            if (l.q_norm_b && (!resolve_weight_buffer(l.q_norm_b, qb, ki) || ki != qi)) return false;
            if (l.k_norm_b && (!resolve_weight_buffer(l.k_norm_b, kb, ki) || ki != qi)) return false;
        }
    }
    if (g.output_norm_kind != BidirNormKind::None) {
        if (!reg(g.output_norm_w, false) || !reg(g.output_norm_b, false)) return false;
    }
    weight_layout_hash = bidir_hash_mix(h, static_cast<uint64_t>(weight_bufs.size()));
    return !weight_bufs.empty();
}

bool BidirRequest::resolve_weight_buffer(const ggml_tensor* t, BufferContext*& out_buf, uint32_t& out_idx) const {
    if (!t || !t->buffer) return false;
    for (size_t i = 0; i < weight_bufs.size(); ++i) {
        if (weight_bufs[i].handle == t->buffer) {
            out_buf = weight_bufs[i].buf;
            out_idx = static_cast<uint32_t>(i);
            return true;
        }
    }
    return false;
}

void BidirRequest::discover_domains() {
    layer_mask_dom.resize(g.layers.size(), 0u);
    layer_rope_dom.resize(g.layers.size(), -1);
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        max_q_dim = std::max(max_q_dim, l.n_heads * l.head_dim);
        max_kv_dim = std::max(max_kv_dim, l.n_kv_heads * l.head_dim);
        max_ffn = std::max(max_ffn, l.ffn_size);
        max_hd = std::max(max_hd, l.head_dim);
        max_n_kv = std::max(max_n_kv, l.n_kv_heads);
        if (l.ffn_kind == BidirFfnKind::SplitGlu) any_split_glu = true;

        const ggml_tensor* eff_mask = resolve_bidir_mask_source(l.kq_mask);
        const uint32_t eff_mask_heads =
            (eff_mask && eff_mask->ne[2] == static_cast<int64_t>(l.n_heads) && l.n_heads > 1u) ? l.n_heads : 1u;
        int found_m = -1;
        for (size_t d = 0; d < mask_domains.size(); ++d) {
            if (mask_domains[d] == eff_mask && mask_domain_heads[d] == eff_mask_heads) {
                found_m = static_cast<int>(d);
                break;
            }
        }
        if (found_m < 0) {
            found_m = static_cast<int>(mask_domains.size());
            mask_domains.push_back(eff_mask);
            mask_domain_heads.push_back(eff_mask_heads);
        }
        layer_mask_dom[i] = static_cast<uint32_t>(found_m);

        if (l.has_rope) {
            const uint32_t rdim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            int found_r = -1;
            for (size_t d = 0; d < rope_domains.size(); ++d) {
                const auto& rd = rope_domains[d];
                if (rd.head_dim == l.head_dim && rd.rotary_dim == rdim &&
                    rd.spec.mode == l.rope.mode && rd.spec.no_trunc == l.rope.no_trunc &&
                    rd.spec.n_ctx_orig == l.rope.n_ctx_orig &&
                    rd.spec.freq_base == l.rope.freq_base &&
                    rd.spec.freq_scale == l.rope.freq_scale &&
                    rd.spec.ext_factor == l.rope.ext_factor &&
                    rd.spec.attn_factor == l.rope.attn_factor &&
                    rd.spec.beta_fast == l.rope.beta_fast &&
                    rd.spec.beta_slow == l.rope.beta_slow &&
                    std::memcmp(rd.spec.sections, l.rope.sections, sizeof(rd.spec.sections)) == 0 &&
                    rd.spec.freq_factors == l.rope.freq_factors &&
                    rd.spec.pos == l.rope.pos) {
                    found_r = static_cast<int>(d);
                    break;
                }
            }
            if (found_r < 0) {
                found_r = static_cast<int>(rope_domains.size());
                rope_domains.push_back(BidirRopeDomain{l.rope, l.head_dim, rdim});
            }
            layer_rope_dom[i] = found_r;
        }
    }

    uint32_t b_kv = 0;
    plan_bidir_attention_scratch(S, max_hd, kv_bucket, b_kv);
    (void)b_kv;
}

bool BidirRequest::stage_input(const CachedBidirPlan& plan) {
    ctx.ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan.act_total_bytes), BackendContext::ScratchPolicy::MapOnGrowth);
    ctx.ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(plan.rope_mask_total_bytes), BackendContext::ScratchPolicy::MapOnGrowth);

    // 1. Prepare input embeddings [S, H] BF16 (fused token + type + pos prologue or direct F32)
    std::vector<uint16_t> inp_bf16(static_cast<size_t>(S) * H);
    if (g.has_fused_prologue && g.tok_embd_w && g.tok_embd_ids) {
        std::vector<int32_t> tok_ids(S);
        if (!read_tensor_to_host(g.tok_embd_ids, tok_ids.data(), static_cast<size_t>(S) * sizeof(int32_t))) {
            return false;
        }
        GgmlType gt{};
        if (!map_ggml_embd_type(g.tok_embd_w->type, gt)) return false;

        const bool has_extra_add = (g.type_embd_w != nullptr) || (g.pos_embd_w != nullptr);
        const bool tok_is_host = (g.tok_embd_w->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_w->buffer));
        if (tok_is_host && !has_extra_add) {
            dequant_embd_rows_to_bf16(g.tok_embd_w, gt, tok_ids.data(), S, H, g.tok_embd_scale, inp_bf16.data());
        } else {
            // Read token rows -> FP32, add optional type_row0 and pos_embd rows, convert to BF16
            std::vector<float> emb_f32(static_cast<size_t>(S) * H, 0.0f);
            if (tok_is_host) {
                dequant_embd_rows_to_bf16(g.tok_embd_w, gt, tok_ids.data(), S, H, g.tok_embd_scale, inp_bf16.data());
                bf16_to_f32_vec(inp_bf16.data(), emb_f32.data(), emb_f32.size());
            } else {
                auto* tb = find_buffer(g.tok_embd_w->buffer);
                if (!tb) return false;
                RepackedTensorInfo rmeta{};
                bool has_repacked = false;
                {
                    std::lock_guard<std::mutex> lk(tb->mu);
                    auto rit = tb->repacked_map.find(tb->offset_of(g.tok_embd_w));
                    if (rit != tb->repacked_map.end() && !rit->second.moe_sliced.enabled() &&
                        rit->second.E == 1u) {
                        rmeta = rit->second;
                        has_repacked = true;
                    }
                }
                if (has_repacked) {
                    const uint32_t K = rmeta.K;
                    if (K != H) return false;
                    const uint32_t row_p0 = (rmeta.weight_bits == 8u) ? K : (K / 2u);
                    const uint32_t row_p1 = (rmeta.weight_bits == 5u)
                                                ? (K / 8u)
                                                : ((rmeta.weight_bits == 6u) ? (K / 4u) : 0u);
                    const uint64_t p1_base = rmeta.w_offset + static_cast<uint64_t>(rmeta.N) * row_p0;
                    const uint32_t q_cnt = K / rmeta.group_size;
                    Dq2PackedWeight row_hp;
                    row_hp.N = 1u;
                    row_hp.K = K;
                    row_hp.group_size = rmeta.group_size;
                    row_hp.weight_bits = rmeta.weight_bits;
                    row_hp.weight_signed = false;
                    row_hp.sym_zp_bf16 = rmeta.sym_zp_bf16;
                    row_hp.weights.resize(static_cast<size_t>(row_p0) + row_p1);
                    const bool sym_2b = row_hp.has_sym_scale_2b();
                    if (sym_2b) row_hp.scale_bf16.resize(q_cnt);
                    else row_hp.scale_zp.resize(q_cnt);
                    const uint64_t q_row_bytes =
                        static_cast<uint64_t>(q_cnt) * (sym_2b ? sizeof(uint16_t) : sizeof(uint32_t));
                    for (uint32_t i = 0; i < S; ++i) {
                        const uint32_t r = static_cast<uint32_t>(std::max<int32_t>(0, tok_ids[i]));
                        if (r >= rmeta.N) continue;
                        tb->ion.download(row_hp.weights.data(), row_p0,
                                         static_cast<size_t>(rmeta.w_offset + static_cast<uint64_t>(r) * row_p0));
                        if (row_p1 > 0u) {
                            tb->ion.download(row_hp.weights.data() + row_p0, row_p1,
                                             static_cast<size_t>(p1_base + static_cast<uint64_t>(r) * row_p1));
                        }
                        if (sym_2b) {
                            tb->ion.download(row_hp.scale_bf16.data(), q_row_bytes,
                                             static_cast<size_t>(rmeta.q_offset + static_cast<uint64_t>(r) * q_row_bytes));
                        } else {
                            tb->ion.download(row_hp.scale_zp.data(), q_row_bytes,
                                             static_cast<size_t>(rmeta.q_offset + static_cast<uint64_t>(r) * q_row_bytes));
                        }
                        auto dq = simulate_dq2_to_f32(row_hp);
                        float* dst = emb_f32.data() + static_cast<size_t>(i) * H;
                        if (g.tok_embd_scale == 1.0f) {
                            std::memcpy(dst, dq.data(), static_cast<size_t>(H) * sizeof(float));
                        } else {
                            for (uint32_t h = 0; h < H; ++h) dst[h] = dq[h] * g.tok_embd_scale;
                        }
                    }
                } else {
                    const uint64_t t_base = tb->offset_of(g.tok_embd_w);
                    const size_t row_b = g.tok_embd_w->nb[1];
                    std::vector<uint8_t> row_raw(row_b);
                    std::vector<uint16_t> row_bf(H);
                    int32_t z = 0;
                    for (uint32_t i = 0; i < S; ++i) {
                        const uint64_t r = static_cast<uint64_t>(std::max<int32_t>(0, tok_ids[i]));
                        tb->read_raw(t_base + r * row_b, row_raw.data(), row_b);
                        detail::gather_embedding_rows(g_thread_pool(), row_raw.data(), 1, row_b, gt,
                                                      &z, 1, H, g.tok_embd_scale, row_bf.data(), false);
                        bf16_to_f32_vec(row_bf.data(), emb_f32.data() + static_cast<size_t>(i) * H, H);
                    }
                }
            }

            if (g.type_embd_w) {
                std::vector<float> type0(H, 0.0f);
                if (g.type_embd_w->type == GGML_TYPE_F32) {
                    if (!read_tensor_to_host(g.type_embd_w, type0.data(), H * sizeof(float))) return false;
                } else {
                    std::vector<float> full_t;
                    if (!read_tensor_as_f32_host(g.type_embd_w, full_t) || full_t.size() < H) return false;
                    std::memcpy(type0.data(), full_t.data(), H * sizeof(float));
                }
                for (uint32_t i = 0; i < S; ++i) {
                    float* dst = emb_f32.data() + static_cast<size_t>(i) * H;
                    for (uint32_t h = 0; h < H; ++h) dst[h] += type0[h];
                }
            }

            if (g.pos_embd_w && g.pos_embd_ids) {
                std::vector<int32_t> pos_ids(S);
                if (!read_tensor_to_host(g.pos_embd_ids, pos_ids.data(), static_cast<size_t>(S) * sizeof(int32_t))) {
                    return false;
                }
                const bool pos_is_host = (g.pos_embd_w->buffer == nullptr || ggml_backend_buffer_is_host(g.pos_embd_w->buffer));
                const size_t pos_row_b = g.pos_embd_w->nb[1];
                std::vector<float> pos_row(H);
                auto* pb = pos_is_host ? nullptr : find_buffer(g.pos_embd_w->buffer);
                const uint64_t p_base = pb ? pb->offset_of(g.pos_embd_w) : 0ULL;
                for (uint32_t i = 0; i < S; ++i) {
                    const uint64_t pr = static_cast<uint64_t>(std::max<int32_t>(0, pos_ids[i]));
                    if (g.pos_embd_w->type == GGML_TYPE_F32) {
                        if (pos_is_host) {
                            std::memcpy(pos_row.data(),
                                        static_cast<const uint8_t*>(g.pos_embd_w->data) + pr * pos_row_b,
                                        H * sizeof(float));
                        } else if (pb) {
                            pb->read_raw(p_base + pr * pos_row_b, pos_row.data(), H * sizeof(float));
                        }
                    } else if (g.pos_embd_w->type == GGML_TYPE_F16) {
                        std::vector<uint16_t> pr16(H);
                        if (pos_is_host) {
                            std::memcpy(pr16.data(),
                                        static_cast<const uint8_t*>(g.pos_embd_w->data) + pr * pos_row_b,
                                        H * sizeof(uint16_t));
                        } else if (pb) {
                            pb->read_raw(p_base + pr * pos_row_b, pr16.data(), H * sizeof(uint16_t));
                        }
                        for (uint32_t h = 0; h < H; ++h) pos_row[h] = f16_to_f32(pr16[h]);
                    } else {
                        return false;
                    }
                    float* dst = emb_f32.data() + static_cast<size_t>(i) * H;
                    for (uint32_t h = 0; h < H; ++h) dst[h] += pos_row[h];
                }
            }
            f32_to_bf16_vec(emb_f32.data(), inp_bf16.data(), emb_f32.size());
        }
    } else {
        std::vector<float> emb_f32(static_cast<size_t>(S) * H);
        if (!read_tensor_to_host(g.input_tensor, emb_f32.data(), emb_f32.size() * sizeof(float))) {
            return false;
        }
        f32_to_bf16_vec(emb_f32.data(), inp_bf16.data(), emb_f32.size());
    }
    ctx.neuron_ion.upload(inp_bf16.data(), inp_bf16.size() * sizeof(uint16_t), plan.off_hidden);
    return true;
}

ggml_status BidirRequest::run(const CachedBidirPlan& plan) {
    std::vector<uint8_t> rm_host(plan.rope_mask_total_bytes, 0);
    std::vector<float> tmp_mask;
    for (size_t d = 0; d < mask_domains.size(); ++d) {
        fill_bidir_mask_f32_from_ggml(mask_domains[d], S, kv_bucket, mask_domain_heads[d], tmp_mask);
        std::memcpy(rm_host.data() + plan.mask_domain_offs[d], tmp_mask.data(),
                    tmp_mask.size() * sizeof(float));
    }
    for (size_t d = 0; d < rope_domains.size(); ++d) {
        const auto& rd = rope_domains[d];
        const bool is_mrope = (rd.spec.mode & (GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) != 0;
        const size_t pos_n = is_mrope ? (4u * S) : S;
        std::vector<int32_t> pos_h(pos_n, 0);
        if (rd.spec.pos && !read_tensor_to_host(rd.spec.pos, pos_h.data(), pos_n * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        std::vector<float> ff_h;
        const float* ff_ptr = nullptr;
        if (rd.spec.freq_factors) {
            ff_h.resize(rd.rotary_dim / 2u);
            if (!read_tensor_to_host(rd.spec.freq_factors, ff_h.data(), ff_h.size() * sizeof(float))) {
                return GGML_STATUS_FAILED;
            }
            ff_ptr = ff_h.data();
        }
        float* cos_dst = reinterpret_cast<float*>(rm_host.data() + plan.rope_domain_cos_offs[d]);
        float* sin_dst = reinterpret_cast<float*>(rm_host.data() + plan.rope_domain_sin_offs[d]);
        compute_ggml_rope_cos_sin(rd.spec, pos_h.data(), ff_ptr, S, rd.head_dim, cos_dst, sin_dst);
    }
    ctx.rope_mask_ion.upload(rm_host.data(), rm_host.size(), 0);

    // 3. Execute 1/2/4-core NPU stage(s) (1 launch for small models; multi-stage for deep encoders)
    MultiFullnetRequest& req = ctx.launch_req;
    for (const auto& stage : plan.stages) {
        req.reset_keep_capacity();
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        for (const auto& wb : stage.weight_bindings) {
            req.inputs.push_back({weight_bufs[wb.first].buf->base_addr, make_tagged_addr(wb.second, 0), 0});
        }
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        stage.cmd.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;
    }

    return pool(plan);
}

ggml_status BidirRequest::pool(const CachedBidirPlan& plan) {
    // 4. Download final hidden states [S, H] BF16 -> FP32 and apply Pooling / Rank / L2Norm
    std::vector<uint16_t> out_bf16(static_cast<size_t>(S) * H);
    ctx.neuron_ion.download(out_bf16.data(), out_bf16.size() * sizeof(uint16_t), plan.off_embd_out);
    std::vector<float> embd_f32(static_cast<size_t>(S) * H);
    bf16_to_f32_vec(out_bf16.data(), embd_f32.data(), embd_f32.size());

    std::vector<float> cur_vec;
    uint32_t n_rows = S;
    uint32_t cur_dim = H;

    auto do_cls_pool = [&](const ggml_tensor* ids_t) -> bool {
        if (!ids_t) return false;
        const uint32_t ns = static_cast<uint32_t>(ggml_nelements(ids_t));
        std::vector<int32_t> ids(ns);
        if (!read_tensor_to_host(ids_t, ids.data(), static_cast<size_t>(ns) * sizeof(int32_t))) return false;
        cur_vec.assign(static_cast<size_t>(ns) * H, 0.0f);
        for (uint32_t s = 0; s < ns; ++s) {
            const uint32_t row = (ids[s] >= 0 && static_cast<uint32_t>(ids[s]) < S) ? static_cast<uint32_t>(ids[s]) : 0u;
            std::memcpy(cur_vec.data() + static_cast<size_t>(s) * H,
                        embd_f32.data() + static_cast<size_t>(row) * H,
                        H * sizeof(float));
        }
        n_rows = ns;
        return true;
    };

    auto do_mean_pool = [&](const ggml_tensor* mean_t) -> bool {
        if (!mean_t) return false;
        const uint32_t m_s = static_cast<uint32_t>(mean_t->ne[0]);
        const uint32_t ns = static_cast<uint32_t>(mean_t->ne[1]);
        std::vector<float> mw(static_cast<size_t>(m_s) * ns);
        if (!read_tensor_to_host(mean_t, mw.data(), mw.size() * sizeof(float))) return false;
        cur_vec.assign(static_cast<size_t>(ns) * H, 0.0f);
        const uint32_t lim = std::min(S, m_s);
        for (uint32_t s = 0; s < ns; ++s) {
            const float* w_col = mw.data() + static_cast<size_t>(s) * m_s;
            float* dst = cur_vec.data() + static_cast<size_t>(s) * H;
            for (uint32_t t = 0; t < lim; ++t) {
                const float wt = w_col[t];
                if (wt == 0.0f) continue;
                const float* src = embd_f32.data() + static_cast<size_t>(t) * H;
                for (uint32_t h = 0; h < H; ++h) dst[h] += wt * src[h];
            }
        }
        n_rows = ns;
        return true;
    };

    if (g.pool_kind == BidirPoolKind::None) {
        cur_vec = std::move(embd_f32);
    } else if (g.pool_kind == BidirPoolKind::ClsOrLast) {
        if (!do_cls_pool(g.pool_ids)) return GGML_STATUS_FAILED;
    } else if (g.pool_kind == BidirPoolKind::Mean) {
        if (!do_mean_pool(g.pool_mean_w)) return GGML_STATUS_FAILED;
    } else if (g.pool_kind == BidirPoolKind::Rank) {
        if (g.rank_uses_mean) {
            if (!do_mean_pool(g.pool_mean_w)) return GGML_STATUS_FAILED;
        } else {
            if (!do_cls_pool(g.pool_ids)) return GGML_STATUS_FAILED;
        }
        auto apply_host_linear = [&](const ggml_tensor* w, const ggml_tensor* b) -> bool {
            std::vector<float> wf, bf;
            if (!read_tensor_as_f32_host(w, wf)) return false;
            if (b && !read_tensor_as_f32_host(b, bf)) return false;
            const uint32_t in_d = static_cast<uint32_t>(w->ne[0]);
            const uint32_t out_d = static_cast<uint32_t>(w->ne[1]);
            std::vector<float> next(static_cast<size_t>(n_rows) * out_d, 0.0f);
            for (uint32_t r = 0; r < n_rows; ++r) {
                const float* xr = cur_vec.data() + static_cast<size_t>(r) * in_d;
                float* yr = next.data() + static_cast<size_t>(r) * out_d;
                for (uint32_t o = 0; o < out_d; ++o) {
                    const float* wo = wf.data() + static_cast<size_t>(o) * in_d;
                    float acc = b ? bf[o] : 0.0f;
                    for (uint32_t k = 0; k < in_d; ++k) acc += xr[k] * wo[k];
                    yr[o] = acc;
                }
            }
            cur_vec = std::move(next);
            cur_dim = out_d;
            return true;
        };
        if (g.cls_w) {
            if (!apply_host_linear(g.cls_w, g.cls_b)) return GGML_STATUS_FAILED;
            if (g.has_cls_act) {
                for (float& v : cur_vec) {
                    switch (g.cls_act) {
                        case UnaryActKind::Tanh: v = std::tanh(v); break;
                        case UnaryActKind::GeluTanh: {
                            const float k = 0.7978845608028654f;
                            v = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
                            break;
                        }
                        case UnaryActKind::GeluErf:
                            v = 0.5f * v * (1.0f + std::erff(v * 0.7071067811865475f));
                            break;
                        case UnaryActKind::Silu: v = v / (1.0f + std::exp(-v)); break;
                        case UnaryActKind::Relu: v = std::max(0.0f, v); break;
                    }
                }
            }
            if (g.cls_norm_kind != BidirNormKind::None && g.cls_norm_w) {
                std::vector<float> nw, nb;
                if (!read_tensor_as_f32_host(g.cls_norm_w, nw)) return GGML_STATUS_FAILED;
                if (g.cls_norm_b && !read_tensor_as_f32_host(g.cls_norm_b, nb)) return GGML_STATUS_FAILED;
                for (uint32_t r = 0; r < n_rows; ++r) {
                    float* row = cur_vec.data() + static_cast<size_t>(r) * cur_dim;
                    float mean = 0.0f;
                    if (g.cls_norm_kind == BidirNormKind::LayerNorm) {
                        for (uint32_t j = 0; j < cur_dim; ++j) mean += row[j];
                        mean /= static_cast<float>(cur_dim);
                    }
                    float var = 0.0f;
                    for (uint32_t j = 0; j < cur_dim; ++j) {
                        float d = row[j] - mean;
                        var += d * d;
                    }
                    const float inv = 1.0f / std::sqrt(var / static_cast<float>(cur_dim) + g.cls_norm_eps);
                    for (uint32_t j = 0; j < cur_dim; ++j) {
                        row[j] = (row[j] - mean) * inv * nw[j] + (g.cls_norm_b ? nb[j] : 0.0f);
                    }
                }
            }
        }
        if (g.cls_out_w) {
            if (!apply_host_linear(g.cls_out_w, g.cls_out_b)) return GGML_STATUS_FAILED;
        }
        if (g.has_cls_softmax) {
            for (uint32_t r = 0; r < n_rows; ++r) {
                float* row = cur_vec.data() + static_cast<size_t>(r) * cur_dim;
                float mx = row[0];
                for (uint32_t j = 1; j < cur_dim; ++j) mx = std::max(mx, row[j]);
                float sm = 0.0f;
                for (uint32_t j = 0; j < cur_dim; ++j) { row[j] = std::exp(row[j] - mx); sm += row[j]; }
                for (uint32_t j = 0; j < cur_dim; ++j) row[j] /= sm;
            }
        }
    }

    if (g.has_l2_norm) {
        const float eps_sq = g.l2_norm_eps * g.l2_norm_eps;
        for (uint32_t r = 0; r < n_rows; ++r) {
            float* row = cur_vec.data() + static_cast<size_t>(r) * cur_dim;
            float ss = 0.0f;
            for (uint32_t j = 0; j < cur_dim; ++j) ss += row[j] * row[j];
            const float inv = 1.0f / std::sqrt(std::max(ss, eps_sq));
            for (uint32_t j = 0; j < cur_dim; ++j) row[j] *= inv;
        }
    }

    write_tensor_from_host(g.output_tensor, cur_vec.data(), cur_vec.size() * sizeof(float), /*cache_only=*/true);
    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace cv84x6::backend
