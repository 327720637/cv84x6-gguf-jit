#include "bidir.hpp"
#include "context.hpp"
#include "conversion.hpp"
#include "bidir_linear.hpp"
#include "workers.hpp"
#include "embedding_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cv84x6::backend {

namespace {

// Convert GGML F16/F32 bidirectional attention mask [mask_cols, S] into CV84X6 F32 [S, kv_bucket]
void fill_bidir_mask_f32_from_ggml(const ggml_tensor* kq_mask,
                                   uint32_t S, uint32_t kv_bucket,
                                   std::vector<float>& out_mask) {
    out_mask.assign(static_cast<size_t>(S) * kv_bucket, -1e9f);
    if (!kq_mask) {
        for (uint32_t i = 0; i < S; ++i) {
            for (uint32_t j = 0; j < S; ++j) {
                out_mask[static_cast<size_t>(i) * kv_bucket + j] = 0.0f;
            }
        }
        return;
    }

    const uint32_t mask_cols = static_cast<uint32_t>(kq_mask->ne[0]);
    const uint32_t mask_rows = static_cast<uint32_t>(kq_mask->ne[1]);
    const uint32_t copy_rows = std::min(S, mask_rows);
    const uint32_t copy_cols = std::min(S, mask_cols);

    if (kq_mask->type == GGML_TYPE_F16) {
        std::vector<uint16_t> raw(static_cast<size_t>(copy_rows) * mask_cols);
        read_tensor_to_host(kq_mask, raw.data(), raw.size() * sizeof(uint16_t));
        for (uint32_t i = 0; i < copy_rows; ++i) {
            const uint16_t* src_row = raw.data() + static_cast<size_t>(i) * mask_cols;
            float* dst_row = out_mask.data() + static_cast<size_t>(i) * kv_bucket;
            for (uint32_t j = 0; j < copy_cols; ++j) {
                float v = f16_to_f32(src_row[j]);
                dst_row[j] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
            }
        }
    } else if (kq_mask->type == GGML_TYPE_F32) {
        std::vector<float> raw(static_cast<size_t>(copy_rows) * mask_cols);
        read_tensor_to_host(kq_mask, raw.data(), raw.size() * sizeof(float));
        for (uint32_t i = 0; i < copy_rows; ++i) {
            const float* src_row = raw.data() + static_cast<size_t>(i) * mask_cols;
            float* dst_row = out_mask.data() + static_cast<size_t>(i) * kv_bucket;
            for (uint32_t j = 0; j < copy_cols; ++j) {
                float v = src_row[j];
                dst_row[j] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
            }
        }
    }
}

// Helper: emit a single linear projection (DQ2 quantized or BF16/F16) + optional F32 bias

} // namespace

bool emit_bidir_linear(MultiCoreCmdBuffer& cmd,
                       BufferContext* wbuf0,
                       BareRuntime& rt,
                       const ggml_tensor* w,
                       const ggml_tensor* b,
                       uint32_t M,
                       uint8_t tag_in, uint64_t off_in,
                       uint8_t tag_out, uint64_t off_out,
                       uint8_t tag_w,
                       uint16_t& msg,
                       bool emit_end_barrier) {
    if (!w || !wbuf0) return false;
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w->ne[1]);

    RepackedTensorInfo rmeta{};
    BufferContext* wb = nullptr;
    if (resolve_weight_meta(w, wb, rmeta) && wb == wbuf0) {
        Dq2MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.group_size = rmeta.group_size;
        mm.weight_bits = rmeta.weight_bits;
        mm.sym_zp_bf16 = rmeta.sym_zp_bf16;
        mm.tag_input = tag_in;
        mm.tag_output = tag_out;
        mm.tag_weight = tag_w;
        mm.tag_scale_zp = tag_w;
        mm.offset_input = off_in;
        mm.offset_output = off_out;
        mm.offset_weight = rmeta.w_offset;
        mm.offset_scale_zp = rmeta.q_offset;
        mm.emit_barriers = false;
        emit_dq2_matmul_4core(cmd, mm);
    } else if (w->type == GGML_TYPE_BF16 && find_buffer(w->buffer) == wbuf0) {
        Bf16MatMulConfig mm;
        mm.M = M;
        mm.K = K;
        mm.N = N;
        mm.tag_input = tag_in;
        mm.tag_output = tag_out;
        mm.tag_weight = tag_w;
        mm.offset_input = off_in;
        mm.offset_output = off_out;
        mm.offset_weight = wbuf0->offset_of(w);
        if (b && find_buffer(b->buffer) == wbuf0) {
            mm.has_bias = true;
            mm.tag_bias = tag_w;
            mm.offset_bias = wbuf0->offset_of(b);
            b = nullptr; // fused in Bf16MatMul!
        }
        mm.emit_barriers = false;
        emit_bf16_matmul_4core(cmd, mm);
    } else {
        (void)rt;
        return false;
    }

    if (b != nullptr) {
        if (find_buffer(b->buffer) != wbuf0) return false;
        cmd.emit_all_cores_barrier(msg++);
        BiasAddConfig bc;
        bc.M = M;
        bc.N = N;
        bc.tag_input = tag_out;
        bc.tag_bias = tag_w;
        bc.tag_output = tag_out;
        bc.offset_input = off_out;
        bc.offset_bias = wbuf0->offset_of(b);
        bc.offset_output = off_out;
        bc.emit_end_barrier = emit_end_barrier;
        bc.barrier_msg_id = msg++;
        emit_bias_add_4core(cmd, bc);
    } else if (emit_end_barrier) {
        cmd.emit_all_cores_barrier(msg++);
    }
    return true;
}

// Helper: emit LayerNorm or RMSNorm into MultiCoreCmdBuffer

namespace {

void emit_bidir_norm(MultiCoreCmdBuffer& cmd,
                     BufferContext* wbuf0,
                     BidirNormKind kind,
                     const ggml_tensor* w,
                     const ggml_tensor* b,
                     float eps,
                     uint32_t M, uint32_t H,
                     uint8_t tag_act, uint64_t off_in, uint64_t off_out,
                     uint8_t tag_w,
                     uint16_t& msg) {
    if (kind == BidirNormKind::None) return;
    if (kind == BidirNormKind::LayerNorm) {
        LayerNormConfig ln;
        ln.M = M;
        ln.hidden = H;
        ln.eps = eps;
        ln.has_bias = (b != nullptr);
        ln.tag_input = tag_act;
        ln.tag_weight = tag_w;
        ln.tag_bias = tag_w;
        ln.tag_output = tag_act;
        ln.offset_input = off_in;
        ln.offset_weight = wbuf0->offset_of(w);
        ln.offset_bias = b ? wbuf0->offset_of(b) : 0ULL;
        ln.offset_output = off_out;
        ln.emit_end_barrier = true;
        ln.barrier_msg_id = msg++;
        emit_layernorm_4core(cmd, ln);
    } else if (kind == BidirNormKind::RmsNorm) {
        RmsNormConfig rn;
        rn.M = M;
        rn.hidden = H;
        rn.eps = eps;
        rn.has_weight = (w != nullptr);
        rn.tag_input = tag_act;
        rn.tag_weight = tag_w;
        rn.tag_output = tag_act;
        rn.offset_input = off_in;
        rn.offset_weight = w ? wbuf0->offset_of(w) : 0ULL;
        rn.offset_output = off_out;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = msg++;
        emit_rmsnorm_4core(cmd, rn);
    }
}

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

// ============================================================================
// 1. Bidirectional Encoder 1/2/4-Core Single-Launch NPU Executor
// ============================================================================


} // namespace

ggml_status execute_matched_bidir_encoder_graph(BackendContext& ctx,
                                                            const MatchedBidirEncoderGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    const ggml_tensor* ref_w = g.layers[0].wo;
    BufferContext* wbuf0 = find_buffer(ref_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    const uint32_t S = g.S;
    const uint32_t H = g.hidden_size;
    const uint32_t num_cores = rt->num_cores();
    const uint32_t core_start = rt->core_start();

    // Verify all layer weights live in wbuf0
    const ggml_backend_buffer_t wbuf0_hdl = ref_w->buffer;
    for (const auto& l : g.layers) {
        if (l.wo->buffer != wbuf0_hdl || l.ffn_down_w->buffer != wbuf0_hdl) {
            return GGML_STATUS_FAILED;
        }
        if (l.wqkv && l.wqkv->buffer != wbuf0_hdl) return GGML_STATUS_FAILED;
        if (!l.wqkv && (l.wq->buffer != wbuf0_hdl || l.wk->buffer != wbuf0_hdl ||
                        l.wv->buffer != wbuf0_hdl)) {
            return GGML_STATUS_FAILED;
        }
    }

    // Discover distinct mask domains (e.g. Global vs SWA) and RoPE domains (e.g. Global vs SWA dual freq_base)
    std::vector<const ggml_tensor*> mask_domains;
    std::vector<uint32_t> layer_mask_dom(g.layers.size(), 0u);
    struct BidirRopeDomain {
        RopeOpSpec spec;
        uint32_t head_dim = 0;
        uint32_t rotary_dim = 0;
    };
    std::vector<BidirRopeDomain> rope_domains;
    std::vector<int32_t> layer_rope_dom(g.layers.size(), -1);

    uint32_t max_q_dim = H, max_kv_dim = H, max_ffn = 0, max_hd = 64u, max_n_kv = 1u;
    bool any_split_glu = false;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        max_q_dim = std::max(max_q_dim, l.n_heads * l.head_dim);
        max_kv_dim = std::max(max_kv_dim, l.n_kv_heads * l.head_dim);
        max_ffn = std::max(max_ffn, l.ffn_size);
        max_hd = std::max(max_hd, l.head_dim);
        max_n_kv = std::max(max_n_kv, l.n_kv_heads);
        if (l.ffn_kind == BidirFfnKind::SplitGlu) any_split_glu = true;

        int found_m = -1;
        for (size_t d = 0; d < mask_domains.size(); ++d) {
            if (mask_domains[d] == l.kq_mask) { found_m = static_cast<int>(d); break; }
        }
        if (found_m < 0) {
            found_m = static_cast<int>(mask_domains.size());
            mask_domains.push_back(l.kq_mask);
        }
        layer_mask_dom[i] = static_cast<uint32_t>(found_m);

        if (l.has_rope) {
            const uint32_t rdim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
            int found_r = -1;
            for (size_t d = 0; d < rope_domains.size(); ++d) {
                const auto& rd = rope_domains[d];
                if (rd.head_dim == l.head_dim && rd.rotary_dim == rdim &&
                    rd.spec.mode == l.rope.mode && rd.spec.freq_base == l.rope.freq_base &&
                    rd.spec.freq_scale == l.rope.freq_scale &&
                    rd.spec.ext_factor == l.rope.ext_factor &&
                    rd.spec.attn_factor == l.rope.attn_factor &&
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

    uint32_t kv_bucket = 0, b_kv = 0;
    plan_bidir_attention_scratch(S, max_hd, kv_bucket, b_kv);
    (void)b_kv;

    // Plan cache key: (structural_hash, S, num_cores, core_start)
    uint64_t plan_key = g.structural_hash;
    plan_key ^= (static_cast<uint64_t>(S) * 0x9e3779b97f4a7c15ULL);
    plan_key ^= (static_cast<uint64_t>(num_cores) << 40) | (static_cast<uint64_t>(core_start) << 48);

    auto& pcache = ctx.bidir_plans;
    auto it_p = pcache.find(plan_key);
    if (it_p != pcache.end() && it_p->second.S == S &&
        it_p->second.num_cores == num_cores && it_p->second.core_start == core_start) {
        ctx.stats.plan_cache_hits++;
    } else {
        ctx.stats.plan_cache_misses++;
        if (pcache.size() >= 16u && !ctx.bidir_lru.empty()) {
            pcache.erase(ctx.bidir_lru.front());
            ctx.bidir_lru.pop_front();
        }

        // Layout scratch activation ION (Tag 4)
        uint64_t cur_off = 0;
        auto alloc_act = [&](uint64_t bytes) -> uint64_t {
            uint64_t a = cur_off;
            cur_off = align_up(cur_off + bytes, 4096ULL);
            return a;
        };
        const uint64_t off_hidden = alloc_act(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_norm = alloc_act(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_qkv = alloc_act(static_cast<uint64_t>(S) * (max_q_dim + 2u * max_kv_dim) * 2ULL);
        const uint64_t off_k = off_qkv + align_up(static_cast<uint64_t>(S) * max_q_dim * 2ULL, 4096ULL);
        const uint64_t off_v = off_k + align_up(static_cast<uint64_t>(S) * max_kv_dim * 2ULL, 4096ULL);
        const uint64_t off_k_scr = alloc_act(static_cast<uint64_t>(max_n_kv) * kv_bucket * max_hd * 2ULL);
        const uint64_t off_v_scr = alloc_act(static_cast<uint64_t>(max_n_kv) * kv_bucket * max_hd * 2ULL);
        const uint64_t off_attn_out = alloc_act(static_cast<uint64_t>(S) * max_q_dim * 2ULL);
        const uint64_t off_proj_tmp = alloc_act(static_cast<uint64_t>(S) * H * 2ULL);
        const uint64_t off_ffn0 = alloc_act(static_cast<uint64_t>(S) * (any_split_glu ? (2u * max_ffn) : max_ffn) * 2ULL);
        const uint64_t off_ffn1 = alloc_act(static_cast<uint64_t>(S) * max_ffn * 2ULL);
        const uint64_t off_ffn_act = alloc_act(static_cast<uint64_t>(S) * max_ffn * 2ULL);
        const uint64_t act_total = cur_off;

        // Layout dynamic RoPE + Mask ION (Tag 10)
        uint64_t rm_off = 0;
        auto alloc_rm = [&](uint64_t bytes) -> uint64_t {
            uint64_t a = rm_off;
            rm_off = align_up(rm_off + bytes, 256ULL);
            return a;
        };
        std::vector<uint64_t> mask_offs(mask_domains.size(), 0ULL);
        for (size_t d = 0; d < mask_domains.size(); ++d) {
            mask_offs[d] = alloc_rm(static_cast<uint64_t>(S) * kv_bucket * sizeof(float));
        }
        std::vector<uint64_t> cos_offs(rope_domains.size(), 0ULL);
        std::vector<uint64_t> sin_offs(rope_domains.size(), 0ULL);
        for (size_t d = 0; d < rope_domains.size(); ++d) {
            const uint64_t cs_bytes = static_cast<uint64_t>(S) * (rope_domains[d].rotary_dim / 2u) * sizeof(float);
            cos_offs[d] = alloc_rm(cs_bytes);
            sin_offs[d] = alloc_rm(cs_bytes);
        }
        const uint64_t rm_total = std::max<uint64_t>(4096ULL, align_up(rm_off, 4096ULL));

        // Build ONE MultiCoreCmdBuffer for the entire bidirectional encoder!
        MultiCoreCmdBuffer cmd(rt->topology());
        uint16_t msg = 0x18;
        cmd.emit_all_cores_barrier(msg++);

        // Optional input tok_norm on NPU
        if (g.has_fused_prologue && g.tok_norm_kind != BidirNormKind::None) {
            emit_bidir_norm(cmd, wbuf0, g.tok_norm_kind, g.tok_norm_w, g.tok_norm_b,
                            g.tok_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden,
                            kTagLayerWeights, msg);
        }

        for (size_t li = 0; li < g.layers.size(); ++li) {
            const auto& l = g.layers[li];

            // 1. Attention input (Pre-Norm or direct hidden for Post-Norm / layer 0 identity)
            uint64_t attn_in = off_hidden;
            if (!l.is_post_norm && l.attn_pre_norm_kind != BidirNormKind::None) {
                emit_bidir_norm(cmd, wbuf0, l.attn_pre_norm_kind, l.attn_pre_norm_w, l.attn_pre_norm_b,
                                l.attn_pre_norm_eps, S, H, kTagActNeuron, off_hidden, off_norm,
                                kTagLayerWeights, msg);
                attn_in = off_norm;
            }

            // 2. QKV projections
            const bool is_fused_qkv = (l.wqkv != nullptr);
            if (is_fused_qkv) {
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.wqkv, l.wqkv_b, S,
                                       kTagActNeuron, attn_in, kTagActNeuron, off_qkv,
                                       kTagLayerWeights, msg, true)) {
                    return GGML_STATUS_FAILED;
                }
            } else {
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.wq, l.wq_b, S,
                                       kTagActNeuron, attn_in, kTagActNeuron, off_qkv,
                                       kTagLayerWeights, msg, false) ||
                    !emit_bidir_linear(cmd, wbuf0, *rt, l.wk, l.wk_b, S,
                                       kTagActNeuron, attn_in, kTagActNeuron, off_k,
                                       kTagLayerWeights, msg, false) ||
                    !emit_bidir_linear(cmd, wbuf0, *rt, l.wv, l.wv_b, S,
                                       kTagActNeuron, attn_in, kTagActNeuron, off_v,
                                       kTagLayerWeights, msg, true)) {
                    return GGML_STATUS_FAILED;
                }
            }

            // 3. Bidirectional 2D-Masked Online FlashAttention
            {
                BidirAttentionConfig ba;
                ba.S = S;
                ba.n_heads = l.n_heads;
                ba.n_kv_heads = l.n_kv_heads;
                ba.head_dim = l.head_dim;
                ba.rotary_dim = (l.has_rope && l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;
                ba.attn_scale = l.attn_scale;
                ba.qkv_planar = !is_fused_qkv;
                ba.apply_rope = l.has_rope;
                ba.rope_interleaved = l.has_rope && ((l.rope.mode & GGML_ROPE_TYPE_NEOX) == 0);
                ba.qk_norm = l.qk_norm_kind;
                ba.qk_norm_has_bias = (l.q_norm_b != nullptr);
                ba.qk_norm_eps = l.qk_norm_eps;
                ba.has_v_norm = l.has_v_norm;
                ba.v_norm_eps = l.v_norm_eps;
                ba.tag_act = kTagActNeuron;
                ba.offset_q = off_qkv;
                ba.offset_k = off_k;
                ba.offset_v = off_v;
                ba.offset_k_scratch = off_k_scr;
                ba.offset_v_scratch = off_v_scr;
                ba.offset_out = off_attn_out;
                ba.tag_qk_norm_w = kTagLayerWeights;
                if (l.qk_norm_kind != BidirNormKind::None) {
                    ba.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                    ba.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                    if (l.q_norm_b) ba.offset_q_norm_b = wbuf0->offset_of(l.q_norm_b);
                    if (l.k_norm_b) ba.offset_k_norm_b = wbuf0->offset_of(l.k_norm_b);
                }
                ba.tag_rope_mask = kTagRopeMask;
                ba.offset_attn_mask = mask_offs[layer_mask_dom[li]];
                if (l.has_rope && layer_rope_dom[li] >= 0) {
                    const size_t rd = static_cast<size_t>(layer_rope_dom[li]);
                    ba.offset_rope_cos = cos_offs[rd];
                    ba.offset_rope_sin = sin_offs[rd];
                }
                ba.emit_end_barrier = true;
                ba.kv_ready_msg_id = msg++;
                ba.barrier_msg_id = msg++;
                emit_bidir_attention_4core(cmd, ba);
            }

            // 4. Output projection (wo + optional wo_b)
            if (!emit_bidir_linear(cmd, wbuf0, *rt, l.wo, l.wo_b, S,
                                   kTagActNeuron, off_attn_out, kTagActNeuron, off_proj_tmp,
                                   kTagLayerWeights, msg, true)) {
                return GGML_STATUS_FAILED;
            }

            // 5. Optional Sandwich attn_post_norm BEFORE residual add
            if (!l.is_post_norm && l.attn_post_norm_before_res && l.attn_post_norm_kind != BidirNormKind::None) {
                emit_bidir_norm(cmd, wbuf0, l.attn_post_norm_kind, l.attn_post_norm_w, l.attn_post_norm_b,
                                l.attn_post_norm_eps, S, H, kTagActNeuron, off_proj_tmp, off_proj_tmp,
                                kTagLayerWeights, msg);
            }

            // 6. Residual Add 1 + Post-Norm (or Pre-FFN Norm)
            {
                ResidualAddConfig ra;
                ra.M = S;
                ra.hidden = H;
                ra.tag_a = kTagActNeuron;
                ra.tag_b = kTagActNeuron;
                ra.tag_output = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.offset_b = off_proj_tmp;
                ra.offset_output = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = msg++;
                emit_residual_add_4core(cmd, ra);
            }

            uint64_t ffn_in = off_hidden;
            if (l.is_post_norm && l.attn_post_norm_kind != BidirNormKind::None) {
                emit_bidir_norm(cmd, wbuf0, l.attn_post_norm_kind, l.attn_post_norm_w, l.attn_post_norm_b,
                                l.attn_post_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden,
                                kTagLayerWeights, msg);
                ffn_in = off_hidden;
            } else if (!l.is_post_norm && l.ffn_pre_norm_kind != BidirNormKind::None) {
                emit_bidir_norm(cmd, wbuf0, l.ffn_pre_norm_kind, l.ffn_pre_norm_w, l.ffn_pre_norm_b,
                                l.ffn_pre_norm_eps, S, H, kTagActNeuron, off_hidden, off_norm,
                                kTagLayerWeights, msg);
                ffn_in = off_norm;
            }

            // 7. FFN (Plain MLP / Separate GLU / Split-GLU) -> off_proj_tmp
            if (l.ffn_kind == BidirFfnKind::PlainMlp) {
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.ffn_up_w, l.ffn_up_b, S,
                                       kTagActNeuron, ffn_in, kTagActNeuron, off_ffn0,
                                       kTagLayerWeights, msg, true)) {
                    return GGML_STATUS_FAILED;
                }
                UnaryActConfig ua;
                ua.M = S;
                ua.N = l.ffn_size;
                ua.kind = l.plain_act;
                ua.tag_input = kTagActNeuron;
                ua.tag_output = kTagActNeuron;
                ua.offset_input = off_ffn0;
                ua.offset_output = off_ffn_act;
                ua.emit_end_barrier = true;
                ua.barrier_msg_id = msg++;
                emit_unary_act_4core(cmd, ua);
            } else if (l.ffn_kind == BidirFfnKind::SplitGlu) {
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.ffn_up_w, l.ffn_up_b, S,
                                       kTagActNeuron, ffn_in, kTagActNeuron, off_ffn0,
                                       kTagLayerWeights, msg, true)) {
                    return GGML_STATUS_FAILED;
                }
                SplitGluConfig sg;
                sg.M = S;
                sg.ffn_size = l.ffn_size;
                sg.act = l.glu_act;
                sg.swapped = l.split_glu_swapped;
                sg.tag_input = kTagActNeuron;
                sg.tag_output = kTagActNeuron;
                sg.offset_input = off_ffn0;
                sg.offset_output = off_ffn_act;
                sg.emit_end_barrier = true;
                sg.barrier_msg_id = msg++;
                emit_split_glu_4core(cmd, sg);
            } else {
                // Separate GLU: try fused in-LMEM SwiGLU/GeGLU when both gate & up are quantized with no bias
                RepackedTensorInfo gm{}, um{};
                BufferContext *gb = nullptr, *ub = nullptr;
                if (!l.ffn_gate_b && !l.ffn_up_b &&
                    resolve_weight_meta(l.ffn_gate_w, gb, gm) && gb == wbuf0 &&
                    resolve_weight_meta(l.ffn_up_w, ub, um) && ub == wbuf0 &&
                    gm.group_size == um.group_size) {
                    Dq2FusedSwiGluConfig fg;
                    fg.M = S;
                    fg.K = H;
                    fg.N = l.ffn_size;
                    fg.group_size = gm.group_size;
                    fg.gate_bits = gm.weight_bits;
                    fg.up_bits = um.weight_bits;
                    fg.act = l.glu_act;
                    fg.gate_sym_zp_bf16 = gm.sym_zp_bf16;
                    fg.up_sym_zp_bf16 = um.sym_zp_bf16;
                    fg.tag_input = kTagActNeuron;
                    fg.tag_output = kTagActNeuron;
                    fg.tag_weight = kTagLayerWeights;
                    fg.tag_scale_zp = kTagLayerWeights;
                    fg.offset_input = ffn_in;
                    fg.offset_output = off_ffn_act;
                    fg.offset_gate_w = gm.w_offset;
                    fg.offset_gate_q = gm.q_offset;
                    fg.offset_up_w = um.w_offset;
                    fg.offset_up_q = um.q_offset;
                    fg.emit_barriers = false;
                    emit_dq2_fused_swiglu_4core(cmd, fg);
                    cmd.emit_all_cores_barrier(msg++);
                } else {
                    if (!emit_bidir_linear(cmd, wbuf0, *rt, l.ffn_gate_w, l.ffn_gate_b, S,
                                           kTagActNeuron, ffn_in, kTagActNeuron, off_ffn0,
                                           kTagLayerWeights, msg, false) ||
                        !emit_bidir_linear(cmd, wbuf0, *rt, l.ffn_up_w, l.ffn_up_b, S,
                                           kTagActNeuron, ffn_in, kTagActNeuron, off_ffn1,
                                           kTagLayerWeights, msg, true)) {
                        return GGML_STATUS_FAILED;
                    }
                    SwiGluConfig sg;
                    sg.M = S;
                    sg.ffn_size = l.ffn_size;
                    sg.act = l.glu_act;
                    sg.tag_gate = kTagActNeuron;
                    sg.tag_up = kTagActNeuron;
                    sg.tag_output = kTagActNeuron;
                    sg.offset_gate = off_ffn0;
                    sg.offset_up = off_ffn1;
                    sg.offset_output = off_ffn_act;
                    sg.emit_end_barrier = true;
                    sg.barrier_msg_id = msg++;
                    emit_swiglu_4core(cmd, sg);
                }
            }

            // Down projection
            if (!emit_bidir_linear(cmd, wbuf0, *rt, l.ffn_down_w, l.ffn_down_b, S,
                                   kTagActNeuron, off_ffn_act, kTagActNeuron, off_proj_tmp,
                                   kTagLayerWeights, msg, true)) {
                return GGML_STATUS_FAILED;
            }

            // Optional Sandwich ffn_post_norm BEFORE residual add
            if (!l.is_post_norm && l.ffn_post_norm_before_res && l.ffn_post_norm_kind != BidirNormKind::None) {
                emit_bidir_norm(cmd, wbuf0, l.ffn_post_norm_kind, l.ffn_post_norm_w, l.ffn_post_norm_b,
                                l.ffn_post_norm_eps, S, H, kTagActNeuron, off_proj_tmp, off_proj_tmp,
                                kTagLayerWeights, msg);
            }

            // 8. Residual Add 2 + Post-FFN Norm
            {
                ResidualAddConfig ra;
                ra.M = S;
                ra.hidden = H;
                ra.tag_a = kTagActNeuron;
                ra.tag_b = kTagActNeuron;
                ra.tag_output = kTagActNeuron;
                ra.offset_a = off_hidden;
                ra.offset_b = off_proj_tmp;
                ra.offset_output = off_hidden;
                ra.emit_end_barrier = true;
                ra.barrier_msg_id = msg++;
                emit_residual_add_4core(cmd, ra);
            }
            if (l.is_post_norm && l.ffn_post_norm_kind != BidirNormKind::None) {
                emit_bidir_norm(cmd, wbuf0, l.ffn_post_norm_kind, l.ffn_post_norm_w, l.ffn_post_norm_b,
                                l.ffn_post_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden,
                                kTagLayerWeights, msg);
            }
        }

        // Optional final output_norm (Pre-Norm encoders)
        if (g.output_norm_kind != BidirNormKind::None) {
            emit_bidir_norm(cmd, wbuf0, g.output_norm_kind, g.output_norm_w, g.output_norm_b,
                            g.output_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden,
                            kTagLayerWeights, msg);
        }

        cmd.finalize();

        CachedBidirPlan plan;
        plan.structural_hash = g.structural_hash;
        plan.S = S;
        plan.num_cores = num_cores;
        plan.core_start = core_start;
        plan.act_total_bytes = act_total;
        plan.off_hidden = off_hidden;
        plan.off_embd_out = off_hidden;
        plan.rope_mask_total_bytes = rm_total;
        plan.mask_domain_offs = std::move(mask_offs);
        plan.rope_domain_cos_offs = std::move(cos_offs);
        plan.rope_domain_sin_offs = std::move(sin_offs);
        plan.cmd = rt->upload_cmd_buffer(cmd);

        it_p = pcache.emplace(plan_key, std::move(plan)).first;
        ctx.bidir_lru.push_back(plan_key);
    }

    const auto& plan = it_p->second;

    // Ensure scratch ION buffers (zero-initialized for NaN-poison determinism)
    auto ensure_ion = [&](IonBuffer& buf, size_t need) {
        if (!buf.valid() || buf.size() < need) {
            buf = rt->alloc_ion(need);
            if (ctx.opt_mmap_ion) buf.map();
            buf.zero();
            rt->sync_all();
            if (&buf == &ctx.neuron_ion) ctx.gdn_wy_ion_addr = 0;
            if (&buf == &ctx.rope_mask_ion) ctx.last_mask_kv_bucket = 0;
        }
    };
    ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan.act_total_bytes));
    ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(plan.rope_mask_total_bytes));

    // 1. Prepare input embeddings [S, H] BF16 (fused token + type + pos prologue or direct F32)
    std::vector<uint16_t> inp_bf16(static_cast<size_t>(S) * H);
    if (g.has_fused_prologue && g.tok_embd_w && g.tok_embd_ids) {
        std::vector<int32_t> tok_ids(S);
        if (!read_tensor_to_host(g.tok_embd_ids, tok_ids.data(), static_cast<size_t>(S) * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
        GgmlType gt{};
        if (!map_ggml_embd_type(g.tok_embd_w->type, gt)) return GGML_STATUS_FAILED;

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
                if (!tb) return GGML_STATUS_FAILED;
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

            if (g.type_embd_w) {
                std::vector<float> type0(H, 0.0f);
                if (g.type_embd_w->type == GGML_TYPE_F32) {
                    if (!read_tensor_to_host(g.type_embd_w, type0.data(), H * sizeof(float))) return GGML_STATUS_FAILED;
                } else {
                    std::vector<float> full_t;
                    if (!read_tensor_as_f32_host(g.type_embd_w, full_t) || full_t.size() < H) return GGML_STATUS_FAILED;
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
                    return GGML_STATUS_FAILED;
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
                        return GGML_STATUS_FAILED;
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
            return GGML_STATUS_FAILED;
        }
        f32_to_bf16_vec(emb_f32.data(), inp_bf16.data(), emb_f32.size());
    }
    ctx.neuron_ion.upload(inp_bf16.data(), inp_bf16.size() * sizeof(uint16_t), plan.off_hidden);

    // 2. Upload real 2D attention mask(s) and per-domain RoPE cos/sin into Tag 10
    std::vector<uint8_t> rm_host(plan.rope_mask_total_bytes, 0);
    std::vector<float> tmp_mask;
    for (size_t d = 0; d < mask_domains.size(); ++d) {
        fill_bidir_mask_f32_from_ggml(mask_domains[d], S, kv_bucket, tmp_mask);
        std::memcpy(rm_host.data() + plan.mask_domain_offs[d], tmp_mask.data(),
                    tmp_mask.size() * sizeof(float));
    }
    for (size_t d = 0; d < rope_domains.size(); ++d) {
        const auto& rd = rope_domains[d];
        const bool is_mrope = (rd.spec.mode & GGML_ROPE_TYPE_MROPE) != 0;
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

    // 3. Single 1/2/4-core NPU Launch!
    MultiFullnetRequest req;
    req.inputs = {
        {ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
        {wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
        {ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0},
    };
    plan.cmd.fill_request(req);
    rt->launch_sync(req);
    ctx.stats.multi_fullnet_launches++;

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
