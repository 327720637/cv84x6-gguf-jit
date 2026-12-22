// ============================================================================
// Bidirectional Encoder, Gated ShortConv, Parallel Dense+MoE, and
// Weightless embd_norm + SWA Dual-RoPE 1/2/4-Core NPU Executor
//
// Included by src/ggml_backend_cv84x6.cpp inside namespace cv84x6.
// Zero hardcoded model/architecture names — 100% pure DAG topology driven.
// ============================================================================

#include "cv84x6/jit_bidir_shortconv.hpp"

#ifdef CV84X6_ENABLE_BMLIB

namespace {

inline bool is_shortconv_or_embdnorm_llm(const MatchedLlmGraph& g) {
    return g.has_shortconv || (g.has_embd_norm && !is_multidomain_llm(g)) ||
           (g.has_lm_head && std::fabs(g.logit_scale - 1.0f) > 1e-6f);
}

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
bool emit_bidir_linear(MultiCoreCmdBuffer& cmd,
                       Cv84x6BufferContext* wbuf0,
                       BareRuntime& rt,
                       const ggml_tensor* w,
                       const ggml_tensor* b,
                       uint32_t M,
                       uint8_t tag_in, uint64_t off_in,
                       uint8_t tag_out, uint64_t off_out,
                       uint8_t tag_w,
                       uint16_t& msg,
                       bool emit_end_barrier = true) {
    if (!w || !wbuf0) return false;
    const uint32_t K = static_cast<uint32_t>(w->ne[0]);
    const uint32_t N = static_cast<uint32_t>(w->ne[1]);

    RepackedTensorInfo rmeta{};
    Cv84x6BufferContext* wb = nullptr;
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
    } else if (w->type == GGML_TYPE_BF16 && g_buf_reg().find(w->buffer) == wbuf0) {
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
        if (b && g_buf_reg().find(b->buffer) == wbuf0) {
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
        if (g_buf_reg().find(b->buffer) != wbuf0) return false;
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
void emit_bidir_norm(MultiCoreCmdBuffer& cmd,
                     Cv84x6BufferContext* wbuf0,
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

static enum ggml_status execute_matched_bidir_encoder_graph(Cv84x6BackendContext& ctx,
                                                            const MatchedBidirEncoderGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    const ggml_tensor* ref_w = g.layers[0].wo;
    Cv84x6BufferContext* wbuf0 = g_buf_reg().find(ref_w->buffer);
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
                Cv84x6BufferContext *gb = nullptr, *ub = nullptr;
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
                auto* tb = g_buf_reg().find(g.tok_embd_w->buffer);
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
                auto* pb = pos_is_host ? nullptr : g_buf_reg().find(g.pos_embd_w->buffer);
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

// ============================================================================
// 2. Gated ShortConv / Parallel Dense+MoE / Weightless embd_norm + SWA Executor
// ============================================================================

static enum ggml_status execute_matched_shortconv_llm_graph(Cv84x6BackendContext& ctx,
                                                            const MatchedLlmGraph& g) {
    BareRuntime* rt = ctx.dev_ctx->ensure_runtime();
    if (!rt) return GGML_STATUS_FAILED;

    Cv84x6BufferContext* wbuf0 = g_buf_reg().find(g.layers[0].attn_norm_w->buffer);
    if (!wbuf0) return GGML_STATUS_FAILED;

    const uint32_t H = g.hidden_size;
    const uint32_t num_cores = rt->num_cores();
    const uint32_t core_start = rt->core_start();

    // 1. Discover KV / SWA / RoPE domains (strictly checking ALL RoPE & mask parameters to prevent collision!)
    struct ScKvDomain {
        Cv84x6BufferContext* kv_buf = nullptr;
        uint32_t max_seq = 0;
        uint32_t n_kv_streams = 1;
        uint32_t n_kv_heads = 0;
        uint32_t head_dim = 0;
        uint32_t rotary_dim = 0;
        uint64_t kv_stream_bytes = 0;
        RopeOpSpec rope;
        const ggml_tensor* kq_mask = nullptr;
        const MatchedLlmLayer* first_layer = nullptr;
        std::vector<int64_t> k_idxs;
        std::vector<uint16_t> mask_f16;
        uint32_t mask_cols = 0;
    };

    std::vector<ScKvDomain> domains;
    std::vector<int32_t> layer_dom(g.layers.size(), -1);
    Cv84x6BufferContext* rec_buf = nullptr;
    const MatchedLlmLayer* first_sc = nullptr;
    uint32_t max_ffn = 0, max_q_dim = H, max_kv_dim = H;

    const ggml_backend_buffer_t wbuf0_hdl = g.layers[0].attn_norm_w->buffer;
    for (size_t i = 0; i < g.layers.size(); ++i) {
        const auto& l = g.layers[i];
        if (l.is_gdn || l.is_hc || l.is_moe || l.is_parallel_dense_moe) {
            return GGML_STATUS_FAILED;
        }
        if (l.attn_norm_w->buffer != wbuf0_hdl || l.w_down->buffer != wbuf0_hdl) {
            return GGML_STATUS_FAILED;
        }
        max_ffn = std::max(max_ffn, l.ffn_size);
        if (l.is_shortconv) {
            if (!first_sc) first_sc = &l;
            if (l.shortconv_states_all && !rec_buf) {
                rec_buf = g_buf_reg().find(l.shortconv_states_all->buffer);
                if (!rec_buf) return GGML_STATUS_FAILED;
            }
            continue;
        }
        max_q_dim = std::max(max_q_dim, l.n_heads * l.head_dim);
        max_kv_dim = std::max(max_kv_dim, l.n_kv_heads * l.head_dim);

        Cv84x6BufferContext* lkv = g_buf_reg().find(l.k_cache->buffer);
        if (!lkv) return GGML_STATUS_FAILED;
        const uint32_t l_max_seq = static_cast<uint32_t>(l.k_cache->ne[1]);
        const uint32_t l_n_streams = static_cast<uint32_t>(std::max<int64_t>(1, l.k_cache->ne[2]));
        const uint32_t rdim = (l.rope.n_dims > 0) ? static_cast<uint32_t>(l.rope.n_dims) : l.head_dim;

        int found = -1;
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dm = domains[d];
            if (dm.kv_buf == lkv && dm.max_seq == l_max_seq &&
                dm.n_kv_heads == l.n_kv_heads && dm.head_dim == l.head_dim &&
                dm.rotary_dim == rdim && dm.kq_mask == l.kq_mask &&
                dm.rope.mode == l.rope.mode && dm.rope.freq_base == l.rope.freq_base &&
                dm.rope.freq_scale == l.rope.freq_scale &&
                dm.rope.ext_factor == l.rope.ext_factor &&
                dm.rope.attn_factor == l.rope.attn_factor &&
                dm.rope.freq_factors == l.rope.freq_factors) {
                found = static_cast<int>(d);
                break;
            }
        }
        if (found < 0) {
            ScKvDomain dm;
            dm.kv_buf = lkv;
            dm.max_seq = l_max_seq;
            dm.n_kv_streams = l_n_streams;
            dm.n_kv_heads = l.n_kv_heads;
            dm.head_dim = l.head_dim;
            dm.rotary_dim = rdim;
            dm.kv_stream_bytes = static_cast<uint64_t>(l.n_kv_heads) * l_max_seq * l.head_dim * 2ULL;
            dm.rope = l.rope;
            dm.kq_mask = l.kq_mask;
            dm.first_layer = &l;
            found = static_cast<int>(domains.size());
            domains.push_back(std::move(dm));
        }
        layer_dom[i] = found;
    }
    if (domains.size() > 2u) return GGML_STATUS_FAILED;

    // 2. Pack transposed time-major shortconv conv_w [L_cache, H] F32 once into wbuf0->transposed_conv_w (Tag 16)
    uint64_t sc_w_base = 0;
    std::vector<uint64_t> sc_w_layer_offs(g.layers.size(), UINT64_MAX);
    if (first_sc) {
        uint64_t total_b = 0;
        for (size_t i = 0; i < g.layers.size(); ++i) {
            if (!g.layers[i].is_shortconv) continue;
            sc_w_layer_offs[i] = total_b;
            total_b = align_up(total_b + static_cast<uint64_t>(g.layers[i].shortconv_kernel) * H * sizeof(float), 256ULL);
        }
        const uint64_t pack_key = 0x5C00CAFE00000000ULL ^ g.structural_hash;
        std::lock_guard<std::mutex> lk(wbuf0->mu);
        auto it_w = wbuf0->transposed_conv_w.find(pack_key);
        if (it_w == wbuf0->transposed_conv_w.end()) {
            std::vector<uint8_t> host_buf(std::max<uint64_t>(4096ULL, total_b), 0);
            for (size_t i = 0; i < g.layers.size(); ++i) {
                if (!g.layers[i].is_shortconv) continue;
                const auto* cw = g.layers[i].shortconv_conv_w;
                const uint32_t K = g.layers[i].shortconv_kernel;
                std::vector<float> raw(static_cast<size_t>(K) * H);
                wbuf0->read_raw(wbuf0->offset_of(cw), raw.data(), raw.size() * sizeof(float));
                float* dst = reinterpret_cast<float*>(host_buf.data() + sc_w_layer_offs[i]);
                for (uint32_t ch = 0; ch < H; ++ch) {
                    for (uint32_t k = 0; k < K; ++k) {
                        dst[static_cast<size_t>(k) * H + ch] = raw[static_cast<size_t>(ch) * K + k];
                    }
                }
            }
            IonBuffer packed_ib = rt->alloc_ion(host_buf.size());
            packed_ib.upload(host_buf.data(), host_buf.size(), 0);
            sc_w_base = packed_ib.device_addr();
            wbuf0->transposed_conv_w.emplace(pack_key, std::move(packed_ib));
        } else {
            sc_w_base = it_w->second.device_addr();
        }
    }

    // 3. Synchronize shortconv recurrent state slots (rs_zero / s_copy / rs_head) via RecurrentMove
    uint32_t sc_n_seqs = 1u;
    uint32_t sc_rs_head = 0u;
    if (first_sc && first_sc->shortconv_states_all && rec_buf) {
        sc_n_seqs = first_sc->shortconv_n_seqs;
        sc_rs_head = first_sc->shortconv_rs_head;
        const uint32_t total_cells = static_cast<uint32_t>(first_sc->shortconv_states_all->ne[1]);
        uint32_t scopy_cnt = 0;
        if (!first_sc->shortconv_rs_in_place && first_sc->shortconv_s_copy) {
            if (first_sc->shortconv_s_copy->ne[0] < 0 ||
                first_sc->shortconv_s_copy->ne[0] > static_cast<int64_t>(total_cells)) {
                return GGML_STATUS_FAILED;
            }
            scopy_cnt = static_cast<uint32_t>(first_sc->shortconv_s_copy->ne[0]);
            ctx.host_scopy_buf.resize(scopy_cnt);
            if (scopy_cnt > 0 &&
                !read_tensor_to_host(first_sc->shortconv_s_copy, ctx.host_scopy_buf.data(),
                                     static_cast<size_t>(scopy_cnt) * sizeof(int32_t))) {
                return GGML_STATUS_FAILED;
            }
        }
        if (scopy_cnt > 0 || first_sc->shortconv_rs_zero >= 0) {
            const detail::RecurrentMove move(total_cells, first_sc->shortconv_rs_zero, sc_rs_head,
                                             ctx.host_scopy_buf.data(), scopy_cnt);
            if (!move.writes.empty()) {
                MultiCoreCmdBuffer mcmd(rt->topology());
                mcmd.emit_all_cores_barrier(0x18);
                for (const auto& l : g.layers) {
                    if (!l.is_shortconv || !l.shortconv_states_all) continue;
                    const uint64_t pitch = static_cast<uint64_t>(l.shortconv_states_all->nb[1]);
                    move.emit(mcmd, 4, rec_buf->offset_of(l.shortconv_states_all),
                              rec_buf->ion.size(), pitch, pitch);
                }
                mcmd.emit_all_cores_barrier(0x19);
                mcmd.finalize();
                UploadedCmdBuffer up = rt->upload_cmd_buffer(mcmd);
                MultiFullnetRequest mreq;
                mreq.inputs = {{rec_buf->base_addr, make_tagged_addr(4, 0), 0}};
                up.fill_request(mreq);
                rt->launch_sync(mreq);
                ctx.stats.multi_fullnet_launches++;
            }
        }
    }

    // 4. Register KV cache layouts & read k_idxs / masks / positions for each FA domain
    for (auto& dm : domains) {
        std::lock_guard<std::mutex> lk(dm.kv_buf->mu);
        if (dm.kv_buf->kv_layouts.empty()) {
            const uint64_t tot = static_cast<uint64_t>(dm.n_kv_streams) * dm.kv_stream_bytes;
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const auto& l = g.layers[i];
                if (l.is_shortconv || layer_dom[i] < 0 || domains[static_cast<size_t>(layer_dom[i])].kv_buf != dm.kv_buf) {
                    continue;
                }
                for (const ggml_tensor* kt : {l.k_cache, l.v_cache}) {
                    if (!kt) continue;
                    const uint64_t boff = dm.kv_buf->offset_of(kt);
                    KvTensorLayout kvl;
                    kvl.base_off = boff;
                    kvl.end_off = boff + tot;
                    kvl.n_kv_heads = l.n_kv_heads;
                    kvl.max_seq = static_cast<uint32_t>(kt->ne[1]);
                    kvl.head_dim = l.head_dim;
                    kvl.n_streams = static_cast<uint32_t>(std::max<int64_t>(1, kt->ne[2]));
                    dm.kv_buf->kv_layouts[boff] = kvl;
                }
            }
        }
    }

    uint32_t global_kv_bucket = 64u;
    for (auto& dm : domains) {
        const auto& l0 = *dm.first_layer;
        if (!l0.k_idxs) return GGML_STATUS_FAILED;
        dm.k_idxs.resize(g.M);
        if (!read_tensor_to_host(l0.k_idxs, dm.k_idxs.data(), g.M * sizeof(int64_t))) return GGML_STATUS_FAILED;

        uint32_t max_cell = 0;
        for (int64_t idx : dm.k_idxs) {
            if (idx >= 0) max_cell = std::max(max_cell, static_cast<uint32_t>(idx) + 1u);
        }
        if (dm.kq_mask) {
            dm.mask_cols = static_cast<uint32_t>(dm.kq_mask->ne[0]);
            dm.mask_f16.resize(static_cast<size_t>(g.M) * dm.mask_cols);
            if (dm.kq_mask->type == GGML_TYPE_F16) {
                if (!read_tensor_to_host(dm.kq_mask, dm.mask_f16.data(), dm.mask_f16.size() * sizeof(uint16_t))) {
                    return GGML_STATUS_FAILED;
                }
            } else {
                std::vector<float> mf(dm.mask_f16.size());
                if (!read_tensor_to_host(dm.kq_mask, mf.data(), mf.size() * sizeof(float))) return GGML_STATUS_FAILED;
                for (size_t k = 0; k < mf.size(); ++k) dm.mask_f16[k] = f32_to_f16(mf[k]);
            }
            for (uint32_t r = 0; r < g.M; ++r) {
                for (uint32_t c = dm.mask_cols; c > max_cell; --c) {
                    float v = f16_to_f32(dm.mask_f16[static_cast<size_t>(r) * dm.mask_cols + (c - 1u)]);
                    if (std::isfinite(v) && v > -1e4f) {
                        max_cell = c;
                        break;
                    }
                }
            }
        }
        const uint32_t db = choose_kv_bucket(max_cell, dm.max_seq, g.M > 1u);
        global_kv_bucket = std::max(global_kv_bucket, db);
    }

    // Read positions [g.M]
    std::vector<int32_t> pos_host(g.M, 0);
    if (!domains.empty() && domains[0].rope.pos) {
        const bool is_mrope = (domains[0].rope.mode & GGML_ROPE_TYPE_MROPE) != 0;
        pos_host.resize(is_mrope ? (4u * g.M) : g.M);
        if (!read_tensor_to_host(domains[0].rope.pos, pos_host.data(), pos_host.size() * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }

    // Read optional inp_out_ids
    std::vector<int32_t> out_ids_host;
    if (g.inp_out_ids && g.n_outputs > 0) {
        out_ids_host.resize(g.n_outputs);
        if (!read_tensor_to_host(g.inp_out_ids, out_ids_host.data(), g.n_outputs * sizeof(int32_t))) {
            return GGML_STATUS_FAILED;
        }
    }

    // 5. Prepare full input embeddings [g.M, H] BF16
    std::vector<uint16_t> full_inp_bf16(static_cast<size_t>(g.M) * H);
    if (g.has_fused_get_rows && g.tok_embd_weight && g.tok_embd_ids &&
        (g.tok_embd_weight->buffer == nullptr || ggml_backend_buffer_is_host(g.tok_embd_weight->buffer))) {
        std::vector<int32_t> tids(g.M);
        if (!read_tensor_to_host(g.tok_embd_ids, tids.data(), g.M * sizeof(int32_t))) return GGML_STATUS_FAILED;
        GgmlType gt{};
        if (!map_ggml_embd_type(g.tok_embd_weight->type, gt)) return GGML_STATUS_FAILED;
        dequant_embd_rows_to_bf16(g.tok_embd_weight, gt, tids.data(), g.M, H, g.tok_embd_scale, full_inp_bf16.data());
    } else {
        std::vector<float> emb_f32(static_cast<size_t>(g.M) * H);
        if (!read_tensor_to_host(g.input_embd, emb_f32.data(), emb_f32.size() * sizeof(float))) {
            return GGML_STATUS_FAILED;
        }
        f32_to_bf16_vec(emb_f32.data(), full_inp_bf16.data(), emb_f32.size());
    }

    // Resolve output head buffer (may differ from wbuf0 for tied output.weight)
    Cv84x6BufferContext* head_buf = wbuf0;
    RepackedTensorInfo lm_meta{};
    if (g.has_lm_head) {
        if (!resolve_weight_meta(g.lm_head_w, head_buf, lm_meta)) return GGML_STATUS_FAILED;
    }

    // Process per-sequence in 256-token chunks so both single-stream and multi-stream (e.g. llama-perplexity n_seq=4)
    // reuse a single cached plan via 256B-aligned Tag base shifts!
    const uint32_t seq_tokens = g.M / std::max<uint32_t>(1u, sc_n_seqs);
    if (seq_tokens * std::max<uint32_t>(1u, sc_n_seqs) != g.M) return GGML_STATUS_FAILED;
    const uint32_t chunk_cap = std::min<uint32_t>(seq_tokens, 256u);
    const bool single_chunk = (sc_n_seqs == 1u && seq_tokens <= chunk_cap);
    std::vector<uint16_t> all_hidden_bf16;
    if (!single_chunk && g.has_lm_head && g.n_outputs > 0) {
        all_hidden_bf16.resize(static_cast<size_t>(g.M) * H);
    }

    // Fixed tag map for this executor:
    //   4 = ActNeuron, 9 = wbuf0, 10 = RopeMask, 11 = head_buf (lm_head), 12 = LogitsOut,
    //   14 = shortconv rec_buf, 16 = shortconv conv_w pack,
    //   5/6 = domain 0 KV read/write (tag 6 shifted by cell*D*2 for zero-recompile M=1 decode!),
    //   7/8 = domain 1 KV read/write
    static constexpr uint8_t kDomKvReadTag[2] = {5u, 7u};
    static constexpr uint8_t kDomKvWriteTag[2] = {6u, 8u};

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

    auto run_chunk = [&](uint32_t tok_start, uint32_t cur_M, uint32_t sc_slot_idx,
                         bool fuse_head_here, uint32_t head_M,
                         uint32_t head_row_start) -> enum ggml_status {
        const bool is_m1_decode = (cur_M == 1u);
        // Compute kv_write_runs (prefill) or 256B-aligned base + sub-256B write offset (M=1 decode).
        // TPU coprocessor firmware requires every Tag user_addr to be 256-byte aligned; for head_dim=64 (128B/cell),
        // odd cells carry sub_256_off=128 inside the command stream (at most 2 cached plans: even/odd).
        std::vector<std::vector<KvWriteRun>> dom_runs(domains.size());
        std::vector<uint64_t> dom_kv_read_shift(domains.size(), 0ULL);
        std::vector<uint64_t> dom_m1_aligned_shift(domains.size(), 0ULL);
        std::vector<uint64_t> dom_m1_sub256_off(domains.size(), 0ULL);
        uint32_t chunk_kv_bucket = 64u;
        for (size_t d = 0; d < domains.size(); ++d) {
            uint32_t max_c = 0;
            auto& runs = dom_runs[d];
            const int64_t c0 = domains[d].k_idxs[tok_start];
            const uint64_t kv_strm = (c0 >= 0) ? (static_cast<uint64_t>(c0) / domains[d].max_seq) : 0ULL;
            dom_kv_read_shift[d] = kv_strm * domains[d].kv_stream_bytes;
            for (uint32_t t = 0; t < cur_M; ++t) {
                const int64_t cell = domains[d].k_idxs[tok_start + t];
                if (cell < 0) continue;
                const uint64_t uc = static_cast<uint64_t>(cell);
                const uint64_t strm = uc / domains[d].max_seq;
                const uint64_t local_c = uc % domains[d].max_seq;
                if (strm != kv_strm) return GGML_STATUS_FAILED;
                max_c = std::max(max_c, static_cast<uint32_t>(local_c) + 1u);
                if (is_m1_decode) {
                    const uint64_t raw_shift = strm * domains[d].kv_stream_bytes +
                                               local_c * static_cast<uint64_t>(domains[d].head_dim) * 2ULL;
                    dom_m1_aligned_shift[d] = raw_shift & ~255ULL;
                    dom_m1_sub256_off[d] = raw_shift & 255ULL;
                } else {
                    if (!runs.empty() &&
                        runs.back().tok_start + runs.back().tok_len == t &&
                        runs.back().cell_offset + runs.back().tok_len == local_c) {
                        runs.back().tok_len++;
                    } else {
                        runs.push_back(KvWriteRun{t, 1u, local_c});
                    }
                }
            }
            if (domains[d].kq_mask) {
                const uint32_t m_lim = std::min(domains[d].mask_cols, domains[d].max_seq);
                for (uint32_t t = 0; t < cur_M; ++t) {
                    const uint16_t* mrow = domains[d].mask_f16.data() + static_cast<size_t>(tok_start + t) * domains[d].mask_cols;
                    for (uint32_t c = m_lim; c > max_c; --c) {
                        float v = f16_to_f32(mrow[c - 1u]);
                        if (std::isfinite(v) && v > -1e4f) { max_c = c; break; }
                    }
                }
            }
            chunk_kv_bucket = std::max(chunk_kv_bucket, choose_kv_bucket(max_c, domains[d].max_seq, !is_m1_decode));
        }

        uint64_t pkey = g.structural_hash;
        pkey ^= (static_cast<uint64_t>(cur_M) * 0x9e3779b97f4a7c15ULL);
        pkey ^= (static_cast<uint64_t>(chunk_kv_bucket) << 20);
        pkey ^= (static_cast<uint64_t>(num_cores) << 40) | (static_cast<uint64_t>(core_start) << 44);
        pkey ^= (fuse_head_here ? (1ULL << 50) : 0ULL) ^ (static_cast<uint64_t>(head_M) << 51) ^
                (static_cast<uint64_t>(head_row_start) << 30);
        if (is_m1_decode) {
            for (size_t d = 0; d < domains.size(); ++d) {
                pkey ^= (dom_m1_sub256_off[d] << (3u + d * 9u)) * 0xbf58476d1ce4e5b9ULL;
            }
        } else {
            for (size_t d = 0; d < dom_runs.size(); ++d) {
                for (const auto& r : dom_runs[d]) {
                    pkey ^= (static_cast<uint64_t>(r.tok_start) << 7) ^ (static_cast<uint64_t>(r.tok_len) << 17) ^
                            (r.cell_offset * 0x517cc1b727220a95ULL);
                }
            }
        }

        auto& cache = ctx.shortconv_plans;
        auto it = cache.find(pkey);
        if (it != cache.end() && it->second.M == cur_M && it->second.kv_bucket == chunk_kv_bucket &&
            it->second.num_cores == num_cores && it->second.core_start == core_start &&
            it->second.includes_head == fuse_head_here && it->second.head_M == head_M) {
            ctx.stats.plan_cache_hits++;
        } else {
            ctx.stats.plan_cache_misses++;
            if (cache.size() >= 16u && !ctx.shortconv_lru.empty()) {
                cache.erase(ctx.shortconv_lru.front());
                ctx.shortconv_lru.pop_front();
            }

            uint64_t acur = 0;
            auto alloc_a = [&](uint64_t b) { uint64_t a = acur; acur = align_up(acur + b, 4096ULL); return a; };
            const uint64_t off_hidden = alloc_a(static_cast<uint64_t>(cur_M) * H * 2ULL);
            const uint64_t off_norm = alloc_a(static_cast<uint64_t>(cur_M) * H * 2ULL);
            const uint64_t off_bcx = alloc_a(static_cast<uint64_t>(cur_M) * 3u * H * 2ULL);
            const uint64_t off_q = alloc_a(static_cast<uint64_t>(cur_M) * max_q_dim * 2ULL);
            const uint64_t off_k = alloc_a(static_cast<uint64_t>(cur_M) * max_kv_dim * 2ULL);
            const uint64_t off_v = alloc_a(static_cast<uint64_t>(cur_M) * max_kv_dim * 2ULL);
            const uint64_t off_attn_out = alloc_a(static_cast<uint64_t>(cur_M) * std::max(max_q_dim, H) * 2ULL);
            const uint64_t off_proj_tmp = alloc_a(static_cast<uint64_t>(cur_M) * H * 2ULL);
            const uint64_t off_ffn_act = alloc_a(static_cast<uint64_t>(cur_M) * max_ffn * 2ULL);
            const uint64_t act_total = acur;

            uint64_t rmcur = 0;
            auto alloc_rm = [&](uint64_t b) { uint64_t a = rmcur; rmcur = align_up(rmcur + b, 256ULL); return a; };
            std::vector<uint64_t> cos_offs(domains.size(), 0ULL);
            std::vector<uint64_t> sin_offs(domains.size(), 0ULL);
            std::vector<uint64_t> mask_offs(domains.size(), 0ULL);
            for (size_t d = 0; d < domains.size(); ++d) {
                const uint64_t cs_b = static_cast<uint64_t>(cur_M) * (domains[d].rotary_dim / 2u) * sizeof(float);
                cos_offs[d] = alloc_rm(cs_b);
                sin_offs[d] = alloc_rm(cs_b);
                mask_offs[d] = alloc_rm(static_cast<uint64_t>(cur_M) * chunk_kv_bucket * sizeof(float));
            }
            const uint64_t rm_total = std::max<uint64_t>(4096ULL, align_up(rmcur, 4096ULL));

            MultiCoreCmdBuffer cmd(rt->topology());
            uint16_t msg = 0x18;
            cmd.emit_all_cores_barrier(msg++);

            // Optional weightless input embd_norm on NPU
            if (g.has_embd_norm) {
                RmsNormConfig en;
                en.M = cur_M;
                en.hidden = H;
                en.eps = g.embd_norm_eps;
                en.has_weight = false;
                en.tag_input = kTagActNeuron;
                en.tag_output = kTagActNeuron;
                en.offset_input = off_hidden;
                en.offset_output = off_hidden;
                en.emit_end_barrier = true;
                en.barrier_msg_id = msg++;
                emit_rmsnorm_4core(cmd, en);
            }

            for (size_t li = 0; li < g.layers.size(); ++li) {
                const auto& l = g.layers[li];

                // Pre-Attention / Pre-Operator RMSNorm
                {
                    RmsNormConfig rn;
                    rn.M = cur_M;
                    rn.hidden = H;
                    rn.eps = l.attn_norm_eps;
                    rn.has_weight = true;
                    rn.tag_input = kTagActNeuron;
                    rn.tag_weight = kTagLayerWeights;
                    rn.tag_output = kTagActNeuron;
                    rn.offset_input = off_hidden;
                    rn.offset_weight = wbuf0->offset_of(l.attn_norm_w);
                    rn.offset_output = off_norm;
                    rn.emit_end_barrier = true;
                    rn.barrier_msg_id = msg++;
                    emit_rmsnorm_4core(cmd, rn);
                }

                if (l.is_shortconv) {
                    // 1. in_proj: [cur_M, H] -> [cur_M, 3*H]
                    if (!emit_bidir_linear(cmd, wbuf0, *rt, l.shortconv_in_proj, nullptr, cur_M,
                                           kTagActNeuron, off_norm, kTagActNeuron, off_bcx,
                                           kTagLayerWeights, msg, true)) {
                        return GGML_STATUS_FAILED;
                    }
                    // 2. Gated Causal Short Convolution core (single-stream slice; slot shifted via Tag base!)
                    GatedShortConvConfig sc;
                    sc.hidden = H;
                    sc.conv_kernel = l.shortconv_kernel;
                    sc.n_seqs = 1u;
                    sc.n_seq_tokens = cur_M;
                    sc.has_state = (l.shortconv_states_all != nullptr);
                    sc.tag_act = kTagActNeuron;
                    sc.offset_bcx = off_bcx;
                    sc.offset_out = off_attn_out;
                    sc.tag_weights = 16u;
                    sc.offset_conv_w = sc_w_layer_offs[li];
                    sc.conv_w_role = PatchRole::None;
                    sc.tag_conv_state = kTagGdnConvState;
                    if (l.shortconv_states_all && rec_buf) {
                        const uint64_t slot_stride = static_cast<uint64_t>(l.shortconv_states_all->nb[1]);
                        sc.offset_conv_state = rec_buf->offset_of(l.shortconv_states_all);
                        sc.conv_state_slot_stride = slot_stride;
                    }
                    sc.conv_state_role = PatchRole::None;
                    sc.emit_end_barrier = true;
                    sc.barrier_msg_id = msg++;
                    emit_gated_shortconv_4core(cmd, sc);

                    // 3. out_proj: [cur_M, H] -> [cur_M, H]
                    if (!emit_bidir_linear(cmd, wbuf0, *rt, l.shortconv_out_proj, nullptr, cur_M,
                                           kTagActNeuron, off_attn_out, kTagActNeuron, off_proj_tmp,
                                           kTagLayerWeights, msg, true)) {
                        return GGML_STATUS_FAILED;
                    }
                } else {
                    // Standard GQA Full Attention layer
                    const size_t di = static_cast<size_t>(layer_dom[li]);
                    const auto& dm = domains[di];
                    const uint8_t kv_r_tag = kDomKvReadTag[di];
                    const uint8_t kv_w_tag = is_m1_decode ? kDomKvWriteTag[di] : kDomKvReadTag[di];

                    // Q, K, V projections (multi-proj when all quantized)
                    RepackedTensorInfo qm{}, km{}, vm{};
                    Cv84x6BufferContext *qb = nullptr, *kb = nullptr, *vb = nullptr;
                    if (resolve_weight_meta(l.wq, qb, qm) && qb == wbuf0 &&
                        resolve_weight_meta(l.wk, kb, km) && kb == wbuf0 &&
                        resolve_weight_meta(l.wv, vb, vm) && vb == wbuf0 &&
                        !l.wq_b && !l.wk_b && !l.wv_b) {
                        Dq2MultiMatMulConfig mm;
                        mm.M = cur_M;
                        mm.K = H;
                        mm.tag_input = kTagActNeuron;
                        mm.offset_input = off_norm;
                        mm.emit_barriers = false;
                        Dq2MultiProjSpec pq;
                        pq.N = l.n_heads * l.head_dim; pq.group_size = qm.group_size; pq.weight_bits = qm.weight_bits;
                        pq.sym_zp_bf16 = qm.sym_zp_bf16; pq.tag_output = kTagActNeuron; pq.offset_output = off_q;
                        pq.tag_weight = kTagLayerWeights; pq.tag_scale_zp = kTagLayerWeights;
                        pq.offset_weight = qm.w_offset; pq.offset_scale_zp = qm.q_offset;
                        Dq2MultiProjSpec pk;
                        pk.N = l.n_kv_heads * l.head_dim; pk.group_size = km.group_size; pk.weight_bits = km.weight_bits;
                        pk.sym_zp_bf16 = km.sym_zp_bf16; pk.tag_output = kTagActNeuron; pk.offset_output = off_k;
                        pk.tag_weight = kTagLayerWeights; pk.tag_scale_zp = kTagLayerWeights;
                        pk.offset_weight = km.w_offset; pk.offset_scale_zp = km.q_offset;
                        Dq2MultiProjSpec pv;
                        pv.N = l.n_kv_heads * l.head_dim; pv.group_size = vm.group_size; pv.weight_bits = vm.weight_bits;
                        pv.sym_zp_bf16 = vm.sym_zp_bf16; pv.tag_output = kTagActNeuron; pv.offset_output = off_v;
                        pv.tag_weight = kTagLayerWeights; pv.tag_scale_zp = kTagLayerWeights;
                        pv.offset_weight = vm.w_offset; pv.offset_scale_zp = vm.q_offset;
                        mm.projs = {pq, pk, pv};
                        emit_dq2_multi_matmul_4core(cmd, mm);
                        cmd.emit_all_cores_barrier(msg++);
                    } else {
                        if (!emit_bidir_linear(cmd, wbuf0, *rt, l.wq, l.wq_b, cur_M,
                                               kTagActNeuron, off_norm, kTagActNeuron, off_q, kTagLayerWeights, msg, false) ||
                            !emit_bidir_linear(cmd, wbuf0, *rt, l.wk, l.wk_b, cur_M,
                                               kTagActNeuron, off_norm, kTagActNeuron, off_k, kTagLayerWeights, msg, false) ||
                            !emit_bidir_linear(cmd, wbuf0, *rt, l.wv, l.wv_b, cur_M,
                                               kTagActNeuron, off_norm, kTagActNeuron, off_v, kTagLayerWeights, msg, true)) {
                            return GGML_STATUS_FAILED;
                        }
                    }

                    // GQA FlashAttention (reusing existing battle-tested emit_gqa_attention_4core!)
                    GqaAttentionConfig ga;
                    ga.M = cur_M;
                    ga.kv_bucket = chunk_kv_bucket;
                    ga.max_seq = dm.max_seq;
                    ga.n_heads = l.n_heads;
                    ga.n_kv_heads = l.n_kv_heads;
                    ga.head_dim = l.head_dim;
                    ga.rotary_dim = dm.rotary_dim;
                    ga.rope_interleaved = ((l.rope.mode & GGML_ROPE_TYPE_NEOX) == 0);
                    ga.attn_scale = l.attn_scale;
                    ga.has_qk_norm = (l.q_norm_w != nullptr && l.k_norm_w != nullptr);
                    ga.has_v_norm = l.has_v_norm;
                    ga.v_norm_eps = l.v_norm_eps;
                    ga.rms_eps = l.qk_norm_eps;
                    ga.n_streams = 1u;
                    ga.kv_write_runs = dom_runs[di];
                    ga.tag_q = kTagActNeuron;
                    ga.tag_k = kTagActNeuron;
                    ga.tag_v = kTagActNeuron;
                    ga.tag_out = kTagActNeuron;
                    ga.offset_q = off_q;
                    ga.offset_k = off_k;
                    ga.offset_v = off_v;
                    ga.offset_out = off_attn_out;
                    ga.tag_qk_norm_w = kTagLayerWeights;
                    if (ga.has_qk_norm) {
                        ga.offset_q_norm_w = wbuf0->offset_of(l.q_norm_w);
                        ga.offset_k_norm_w = wbuf0->offset_of(l.k_norm_w);
                    }
                    ga.tag_kv_k_read = kv_r_tag;
                    ga.tag_kv_v_read = kv_r_tag;
                    ga.tag_kv_k_write = kv_w_tag;
                    ga.tag_kv_v_write = kv_w_tag;
                    ga.offset_kv_k_read = dm.kv_buf->offset_of(l.k_cache);
                    ga.offset_kv_v_read = dm.kv_buf->offset_of(l.v_cache);
                    ga.offset_kv_k_write = dm.kv_buf->offset_of(l.k_cache) + dom_m1_sub256_off[di];
                    ga.offset_kv_v_write = dm.kv_buf->offset_of(l.v_cache) + dom_m1_sub256_off[di];
                    ga.tag_rope_mask = kTagRopeMask;
                    ga.offset_rope_cos = cos_offs[di];
                    ga.offset_rope_sin = sin_offs[di];
                    ga.offset_attn_mask = mask_offs[di];
                    ga.emit_end_barrier = true;
                    ga.kv_ready_msg_id = msg++;
                    ga.barrier_msg_id = msg++;
                    emit_gqa_attention_4core(cmd, ga);

                    // O projection
                    if (!emit_bidir_linear(cmd, wbuf0, *rt, l.wo, l.wo_b, cur_M,
                                           kTagActNeuron, off_attn_out, kTagActNeuron, off_proj_tmp,
                                           kTagLayerWeights, msg, true)) {
                        return GGML_STATUS_FAILED;
                    }
                }

                // Optional post-attention RMSNorm (sandwich)
                if (l.attn_post_norm_w) {
                    RmsNormConfig pn;
                    pn.M = cur_M; pn.hidden = H; pn.eps = l.attn_post_norm_eps;
                    pn.tag_input = kTagActNeuron; pn.tag_weight = kTagLayerWeights; pn.tag_output = kTagActNeuron;
                    pn.offset_input = off_proj_tmp; pn.offset_weight = wbuf0->offset_of(l.attn_post_norm_w);
                    pn.offset_output = off_proj_tmp; pn.emit_end_barrier = true; pn.barrier_msg_id = msg++;
                    emit_rmsnorm_4core(cmd, pn);
                }

                // Fused ResidualAdd 1 + Pre-FFN RMSNorm
                {
                    ResidualRmsNormConfig rr;
                    rr.M = cur_M;
                    rr.hidden = H;
                    rr.eps = l.ffn_norm_eps;
                    rr.tag_a = kTagActNeuron;
                    rr.tag_b = kTagActNeuron;
                    rr.tag_weight = kTagLayerWeights;
                    rr.tag_hidden_out = kTagActNeuron;
                    rr.tag_norm_out = kTagActNeuron;
                    rr.offset_a = off_hidden;
                    rr.offset_b = off_proj_tmp;
                    rr.offset_weight = wbuf0->offset_of(l.ffn_norm_w);
                    rr.offset_hidden_out = off_hidden;
                    rr.offset_norm_out = off_norm;
                    rr.emit_end_barrier = true;
                    rr.barrier_msg_id = msg++;
                    emit_residual_rmsnorm_4core(cmd, rr);
                }

                // Dense GLU FFN (fused in-LMEM gate+up+act -> down)
                {
                    RepackedTensorInfo gm{}, um{};
                    Cv84x6BufferContext *gb = nullptr, *ub = nullptr;
                    if (!resolve_weight_meta(l.w_gate, gb, gm) || gb != wbuf0 ||
                        !resolve_weight_meta(l.w_up, ub, um) || ub != wbuf0) {
                        return GGML_STATUS_FAILED;
                    }
                    Dq2FusedSwiGluConfig fg;
                    fg.M = cur_M; fg.K = H; fg.N = l.ffn_size;
                    fg.group_size = gm.group_size;
                    fg.gate_bits = gm.weight_bits; fg.up_bits = um.weight_bits;
                    fg.act = l.ffn_glu_act;
                    fg.gate_sym_zp_bf16 = gm.sym_zp_bf16; fg.up_sym_zp_bf16 = um.sym_zp_bf16;
                    fg.tag_input = kTagActNeuron; fg.tag_output = kTagActNeuron;
                    fg.tag_weight = kTagLayerWeights; fg.tag_scale_zp = kTagLayerWeights;
                    fg.offset_input = off_norm; fg.offset_output = off_ffn_act;
                    fg.offset_gate_w = gm.w_offset; fg.offset_gate_q = gm.q_offset;
                    fg.offset_up_w = um.w_offset; fg.offset_up_q = um.q_offset;
                    fg.emit_barriers = false;
                    emit_dq2_fused_swiglu_4core(cmd, fg);
                    cmd.emit_all_cores_barrier(msg++);
                }
                if (!emit_bidir_linear(cmd, wbuf0, *rt, l.w_down, nullptr, cur_M,
                                       kTagActNeuron, off_ffn_act, kTagActNeuron, off_proj_tmp,
                                       kTagLayerWeights, msg, true)) {
                    return GGML_STATUS_FAILED;
                }

                if (l.ffn_post_norm_w) {
                    RmsNormConfig pn;
                    pn.M = cur_M; pn.hidden = H; pn.eps = l.ffn_post_norm_eps;
                    pn.tag_input = kTagActNeuron; pn.tag_weight = kTagLayerWeights; pn.tag_output = kTagActNeuron;
                    pn.offset_input = off_proj_tmp; pn.offset_weight = wbuf0->offset_of(l.ffn_post_norm_w);
                    pn.offset_output = off_proj_tmp; pn.emit_end_barrier = true; pn.barrier_msg_id = msg++;
                    emit_rmsnorm_4core(cmd, pn);
                }

                // Residual Add 2
                {
                    ResidualAddConfig ra;
                    ra.M = cur_M; ra.hidden = H;
                    ra.tag_a = kTagActNeuron; ra.tag_b = kTagActNeuron; ra.tag_output = kTagActNeuron;
                    ra.offset_a = off_hidden; ra.offset_b = off_proj_tmp; ra.offset_output = off_hidden;
                    ra.emit_end_barrier = true; ra.barrier_msg_id = msg++;
                    emit_residual_add_4core(cmd, ra);
                }
            }

            // Optional Output Head fused into the SAME single launch!
            uint64_t logits_b = 0;
            if (fuse_head_here && g.has_output_norm && g.has_lm_head && head_M > 0) {
                const uint64_t head_in_off = off_hidden + static_cast<uint64_t>(head_row_start) * H * 2ULL;
                RmsNormConfig on;
                on.M = head_M; on.hidden = H; on.eps = g.output_norm_eps;
                on.has_weight = true;
                on.weight_scale = g.logit_scale; // Fold linear logit_scale into output_norm cleanly!
                on.tag_input = kTagActNeuron;
                on.tag_weight = (g.output_norm_w->buffer == wbuf0_hdl) ? kTagLayerWeights : kTagHeadWeights;
                on.tag_output = kTagActNeuron;
                on.offset_input = head_in_off;
                on.offset_weight = (g.output_norm_w->buffer == wbuf0_hdl)
                                       ? wbuf0->offset_of(g.output_norm_w)
                                       : head_buf->offset_of(g.output_norm_w);
                on.offset_output = off_norm;
                on.emit_end_barrier = true;
                on.barrier_msg_id = msg++;
                emit_rmsnorm_4core(cmd, on);

                Dq2MatMulConfig lm;
                lm.M = head_M; lm.K = H; lm.N = g.vocab_size;
                lm.group_size = lm_meta.group_size;
                lm.weight_bits = lm_meta.weight_bits;
                lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
                lm.tag_input = kTagActNeuron;
                lm.tag_output = kTagLogitsOut;
                lm.tag_weight = kTagHeadWeights;
                lm.tag_scale_zp = kTagHeadWeights;
                lm.offset_input = off_norm;
                lm.offset_output = 0ULL;
                lm.offset_weight = lm_meta.w_offset;
                lm.offset_scale_zp = lm_meta.q_offset;
                lm.emit_barriers = false;
                emit_dq2_matmul_4core(cmd, lm);
                if (g.logit_softcap > 0.0f) {
                    cmd.emit_all_cores_barrier(msg++);
                    LogitSoftcapConfig sc;
                    sc.M = head_M; sc.N = g.vocab_size; sc.cap = g.logit_softcap;
                    sc.tag_input = kTagLogitsOut; sc.tag_output = kTagLogitsOut;
                    sc.emit_end_barrier = true; sc.barrier_msg_id = msg++;
                    emit_logit_softcap_4core(cmd, sc);
                } else {
                    cmd.emit_all_cores_barrier(msg++);
                }
                logits_b = align_up(static_cast<uint64_t>(head_M) * g.vocab_size * 2ULL, 4096ULL);
            }

            cmd.finalize();
            CachedShortConvLlmPlan plan;
            plan.key = pkey;
            plan.M = cur_M;
            plan.kv_bucket = chunk_kv_bucket;
            plan.num_cores = num_cores;
            plan.core_start = core_start;
            plan.includes_head = fuse_head_here;
            plan.head_M = head_M;
            plan.act_total_bytes = act_total;
            plan.off_hidden = off_hidden;
            plan.off_norm = off_norm;
            plan.rm_total_bytes = rm_total;
            plan.dom_cos_offs = std::move(cos_offs);
            plan.dom_sin_offs = std::move(sin_offs);
            plan.dom_mask_offs = std::move(mask_offs);
            plan.logits_bytes = logits_b;
            plan.cmd = rt->upload_cmd_buffer(cmd);
            it = cache.emplace(pkey, std::move(plan)).first;
            ctx.shortconv_lru.push_back(pkey);
        }

        const auto& plan = it->second;
        ensure_ion(ctx.neuron_ion, static_cast<size_t>(plan.act_total_bytes));
        ensure_ion(ctx.rope_mask_ion, static_cast<size_t>(plan.rm_total_bytes));
        if (plan.logits_bytes > 0) {
            ensure_ion(ctx.logits_ion, static_cast<size_t>(plan.logits_bytes));
        }

        // Upload chunk input embeddings (mapped ION zero-ioctl fast path!)
        const size_t inp_bytes = static_cast<size_t>(cur_M) * H * sizeof(uint16_t);
        uint8_t* m_neu = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.neuron_ion.map()) : nullptr;
        if (m_neu) {
            std::memcpy(m_neu + plan.off_hidden,
                        full_inp_bf16.data() + static_cast<size_t>(tok_start) * H, inp_bytes);
            ctx.neuron_ion.flush(plan.off_hidden, inp_bytes);
        } else {
            ctx.neuron_ion.upload(full_inp_bf16.data() + static_cast<size_t>(tok_start) * H,
                                  inp_bytes, plan.off_hidden);
        }

        // Upload per-domain RoPE cos/sin & attention mask for this chunk
        uint8_t* m_rm = ctx.opt_mmap_ion ? static_cast<uint8_t*>(ctx.rope_mask_ion.map()) : nullptr;
        std::vector<uint8_t> rm_host;
        uint8_t* rm_ptr = m_rm;
        if (!rm_ptr) {
            rm_host.assign(plan.rm_total_bytes, 0);
            rm_ptr = rm_host.data();
        }
        for (size_t d = 0; d < domains.size(); ++d) {
            const auto& dm = domains[d];
            std::vector<float> ff_h;
            const float* ff_ptr = nullptr;
            if (dm.rope.freq_factors) {
                ff_h.resize(dm.rotary_dim / 2u);
                if (!read_tensor_to_host(dm.rope.freq_factors, ff_h.data(), ff_h.size() * sizeof(float))) {
                    return GGML_STATUS_FAILED;
                }
                ff_ptr = ff_h.data();
            }
            float* cos_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_cos_offs[d]);
            float* sin_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_sin_offs[d]);
            compute_ggml_rope_cos_sin(dm.rope, pos_host.data() + tok_start, ff_ptr,
                                      cur_M, dm.head_dim, cos_dst, sin_dst);

            float* m_dst = reinterpret_cast<float*>(rm_ptr + plan.dom_mask_offs[d]);
            std::fill(m_dst, m_dst + static_cast<size_t>(cur_M) * chunk_kv_bucket, -1e9f);
            const uint32_t copy_c = std::min(chunk_kv_bucket, dm.mask_cols);
            for (uint32_t t = 0; t < cur_M; ++t) {
                const uint16_t* src_r = dm.mask_f16.data() + static_cast<size_t>(tok_start + t) * dm.mask_cols;
                float* dst_r = m_dst + static_cast<size_t>(t) * chunk_kv_bucket;
                for (uint32_t c = 0; c < copy_c; ++c) {
                    float v = f16_to_f32(src_r[c]);
                    dst_r[c] = (std::isfinite(v) && v > -1e4f) ? v : -1e9f;
                }
            }
        }
        if (m_rm) {
            ctx.rope_mask_ion.flush(0, plan.rm_total_bytes);
            ctx.last_mask_kv_bucket = 0;
        } else {
            ctx.rope_mask_ion.upload(rm_host.data(), rm_host.size(), 0);
            ctx.last_mask_kv_bucket = 0;
        }

        MultiFullnetRequest req;
        req.inputs.push_back({ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0});
        req.inputs.push_back({wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0});
        req.inputs.push_back({ctx.rope_mask_ion.device_addr(), make_tagged_addr(kTagRopeMask, 0), 0});
        for (size_t d = 0; d < domains.size(); ++d) {
            req.inputs.push_back({domains[d].kv_buf->base_addr + dom_kv_read_shift[d],
                                  make_tagged_addr(kDomKvReadTag[d], 0), 0});
            if (is_m1_decode) {
                req.inputs.push_back({domains[d].kv_buf->base_addr + dom_m1_aligned_shift[d],
                                      make_tagged_addr(kDomKvWriteTag[d], 0), 0});
            }
        }
        if (rec_buf && first_sc && first_sc->shortconv_states_all) {
            const uint64_t sc_slot_shift = static_cast<uint64_t>(sc_slot_idx) *
                                           static_cast<uint64_t>(first_sc->shortconv_states_all->nb[1]);
            req.inputs.push_back({rec_buf->base_addr + sc_slot_shift,
                                  make_tagged_addr(kTagGdnConvState, 0), 0});
        }
        if (sc_w_base != 0) {
            req.inputs.push_back({sc_w_base, make_tagged_addr(16u, 0), 0});
        }
        if (plan.includes_head && head_buf) {
            req.inputs.push_back({head_buf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0});
            req.outputs.push_back({ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0});
        }

        plan.cmd.fill_request(req);
        rt->launch_sync(req);
        ctx.stats.multi_fullnet_launches++;

        if (!all_hidden_bf16.empty()) {
            ctx.neuron_ion.download(all_hidden_bf16.data() + static_cast<size_t>(tok_start) * H,
                                    static_cast<size_t>(cur_M) * H * sizeof(uint16_t), plan.off_hidden);
        }
        return GGML_STATUS_SUCCESS;
    };

    // Determine if we can fuse output head directly into the single launch!
    bool head_fused_directly = false;
    uint32_t fused_head_row0 = 0;
    if (single_chunk && g.has_lm_head && g.n_outputs > 0) {
        if (!g.inp_out_ids) {
            head_fused_directly = true;
            fused_head_row0 = 0;
        } else if (g.n_outputs == 1u && out_ids_host[0] >= 0 &&
                   static_cast<uint32_t>(out_ids_host[0]) < g.M) {
            head_fused_directly = true;
            fused_head_row0 = static_cast<uint32_t>(out_ids_host[0]);
        } else {
            // Check contiguous range [r0 .. r0 + n_outputs - 1]
            bool contig = (out_ids_host[0] >= 0);
            for (uint32_t i = 1; contig && i < g.n_outputs; ++i) {
                if (out_ids_host[i] != out_ids_host[0] + static_cast<int32_t>(i)) contig = false;
            }
            if (contig && static_cast<uint32_t>(out_ids_host[0]) + g.n_outputs <= g.M) {
                head_fused_directly = true;
                fused_head_row0 = static_cast<uint32_t>(out_ids_host[0]);
            }
        }
    }

    if (single_chunk) {
        auto st = run_chunk(0, g.M, sc_rs_head, head_fused_directly,
                            head_fused_directly ? g.n_outputs : 0u, fused_head_row0);
        if (st != GGML_STATUS_SUCCESS) return st;
    } else {
        for (uint32_t s = 0; s < std::max<uint32_t>(1u, sc_n_seqs); ++s) {
            const uint32_t seq_base = s * seq_tokens;
            for (uint32_t t0 = 0; t0 < seq_tokens; t0 += chunk_cap) {
                const uint32_t cm = std::min(chunk_cap, seq_tokens - t0);
                auto st = run_chunk(seq_base + t0, cm, sc_rs_head + s, false, 0u, 0u);
                if (st != GGML_STATUS_SUCCESS) return st;
            }
        }
    }

    // If head was not fused into the single launch, gather requested output rows and run standalone NPU head
    if (g.has_lm_head && g.n_outputs > 0 && !head_fused_directly) {
        if (all_hidden_bf16.empty()) {
            all_hidden_bf16.resize(static_cast<size_t>(g.M) * H);
            ctx.neuron_ion.download(all_hidden_bf16.data(), all_hidden_bf16.size() * sizeof(uint16_t), 0);
        }
        std::vector<uint16_t> sel_bf16(static_cast<size_t>(g.n_outputs) * H);
        for (uint32_t i = 0; i < g.n_outputs; ++i) {
            const uint32_t src_r = g.inp_out_ids ? static_cast<uint32_t>(out_ids_host[i]) : i;
            std::memcpy(sel_bf16.data() + static_cast<size_t>(i) * H,
                        all_hidden_bf16.data() + static_cast<size_t>(src_r) * H,
                        H * sizeof(uint16_t));
        }
        const uint64_t need_act = align_up(static_cast<uint64_t>(g.n_outputs) * H * 2ULL, 4096ULL) * 2ULL;
        const uint64_t need_log = align_up(static_cast<uint64_t>(g.n_outputs) * g.vocab_size * 2ULL, 4096ULL);
        if (!ctx.neuron_ion.valid() || ctx.neuron_ion.size() < need_act) ctx.neuron_ion = rt->alloc_ion(need_act);
        if (!ctx.logits_ion.valid() || ctx.logits_ion.size() < need_log) ctx.logits_ion = rt->alloc_ion(need_log);
        const uint64_t h_off = 0ULL;
        const uint64_t n_off = align_up(static_cast<uint64_t>(g.n_outputs) * H * 2ULL, 4096ULL);
        ctx.neuron_ion.upload(sel_bf16.data(), sel_bf16.size() * sizeof(uint16_t), h_off);

        MultiCoreCmdBuffer hcmd(rt->topology());
        uint16_t msg = 0x18;
        hcmd.emit_all_cores_barrier(msg++);
        RmsNormConfig on;
        on.M = g.n_outputs; on.hidden = H; on.eps = g.output_norm_eps;
        on.has_weight = true; on.weight_scale = g.logit_scale;
        on.tag_input = kTagActNeuron;
        on.tag_weight = (g.output_norm_w->buffer == wbuf0_hdl) ? kTagLayerWeights : kTagHeadWeights;
        on.tag_output = kTagActNeuron;
        on.offset_input = h_off;
        on.offset_weight = (g.output_norm_w->buffer == wbuf0_hdl)
                               ? wbuf0->offset_of(g.output_norm_w)
                               : head_buf->offset_of(g.output_norm_w);
        on.offset_output = n_off;
        on.emit_end_barrier = true;
        on.barrier_msg_id = msg++;
        emit_rmsnorm_4core(hcmd, on);

        Dq2MatMulConfig lm;
        lm.M = g.n_outputs; lm.K = H; lm.N = g.vocab_size;
        lm.group_size = lm_meta.group_size; lm.weight_bits = lm_meta.weight_bits;
        lm.sym_zp_bf16 = lm_meta.sym_zp_bf16;
        lm.tag_input = kTagActNeuron; lm.tag_output = kTagLogitsOut;
        lm.tag_weight = kTagHeadWeights; lm.tag_scale_zp = kTagHeadWeights;
        lm.offset_input = n_off; lm.offset_output = 0ULL;
        lm.offset_weight = lm_meta.w_offset; lm.offset_scale_zp = lm_meta.q_offset;
        lm.emit_barriers = false;
        emit_dq2_matmul_4core(hcmd, lm);
        if (g.logit_softcap > 0.0f) {
            hcmd.emit_all_cores_barrier(msg++);
            LogitSoftcapConfig sc;
            sc.M = g.n_outputs; sc.N = g.vocab_size; sc.cap = g.logit_softcap;
            sc.tag_input = kTagLogitsOut; sc.tag_output = kTagLogitsOut;
            sc.emit_end_barrier = true; sc.barrier_msg_id = msg++;
            emit_logit_softcap_4core(hcmd, sc);
        } else {
            hcmd.emit_all_cores_barrier(msg++);
        }
        hcmd.finalize();
        UploadedCmdBuffer hup = rt->upload_cmd_buffer(hcmd);
        MultiFullnetRequest hreq;
        hreq.inputs = {
            {ctx.neuron_ion.device_addr(), make_tagged_addr(kTagActNeuron, 0), 0},
            {wbuf0->base_addr, make_tagged_addr(kTagLayerWeights, 0), 0},
            {head_buf->base_addr, make_tagged_addr(kTagHeadWeights, 0), 0},
        };
        hreq.outputs = {
            {ctx.logits_ion.device_addr(), make_tagged_addr(kTagLogitsOut, 0), 0},
        };
        hup.fill_request(hreq);
        rt->launch_sync(hreq);
        ctx.stats.multi_fullnet_launches++;
    }

    // 6. Deliver logits / backend sampling
    if (g.has_lm_head && g.n_outputs > 0 && g.logits_tensor) {
        const size_t total_elems = static_cast<size_t>(g.n_outputs) * g.vocab_size;
        std::vector<uint16_t> log_bf16(total_elems);
        ctx.logits_ion.download(log_bf16.data(), total_elems * sizeof(uint16_t), 0);

        if (g.sampling_tail.valid && ctx.opt_stoch_sampling) {
            execute_bf16_sampling_chain(ctx, g, log_bf16.data(), g.vocab_size);
        } else if (!g.sampled_rows.empty()) {
            for (const auto& sr : g.sampled_rows) {
                const uint32_t r = std::min(sr.row_idx, g.n_outputs - 1u);
                const uint16_t* row_ptr = log_bf16.data() + static_cast<size_t>(r) * g.vocab_size;
                const uint32_t best = argmax_bf16_neon(row_ptr, g.vocab_size);
                int32_t tok = static_cast<int32_t>(best);
                if (sr.is_temp0_greedy) {
                    if (sr.candidates) write_tensor_from_host(sr.candidates, &tok, sizeof(int32_t), true);
                    if (sr.logits_tensor && sr.logits_tensor != g.logits_tensor) {
                        float ml = bf16_to_f32(row_ptr[best]);
                        write_tensor_from_host(sr.logits_tensor, &ml, sizeof(float), true);
                    }
                }
                write_tensor_from_host(sr.token_tensor, &tok, sizeof(int32_t), true);
            }
            ctx.stats.backend_argmax_hits += g.sampled_rows.size();
        } else {
            std::vector<float> log_f32(total_elems);
            bf16_to_f32_vec(log_bf16.data(), log_f32.data(), total_elems);
            write_tensor_from_host(g.logits_tensor, log_f32.data(), total_elems * sizeof(float), /*cache_only=*/true);
        }
    }

    ctx.stats.llm_fused_calls++;
    return GGML_STATUS_SUCCESS;
}

} // namespace

#endif // CV84X6_ENABLE_BMLIB
