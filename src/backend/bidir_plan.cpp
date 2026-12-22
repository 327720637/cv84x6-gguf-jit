#include "bidir_request.hpp"
#include "bidir_linear.hpp"
#include "embedding_rows.hpp"

#include <algorithm>

namespace cv84x6::backend {

namespace {

void emit_bidir_norm(MultiCoreCmdBuffer& cmd, BufferContext* wbuf0, BidirNormKind kind, const ggml_tensor* w,
                     const ggml_tensor* b, float eps, uint32_t M, uint32_t H, uint8_t tag_act, uint64_t off_in,
                     uint64_t off_out, uint8_t tag_w, uint16_t& msg) {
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

} // namespace

const CachedBidirPlan* BidirRequest::lookup_plan() {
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
                    return nullptr;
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
                    return nullptr;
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
                return nullptr;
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
                    return nullptr;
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
                    return nullptr;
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
                        return nullptr;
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
                return nullptr;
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
    return &it_p->second;
}

} // namespace cv84x6::backend
