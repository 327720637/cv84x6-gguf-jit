#include "bidir_request.hpp"
#include "bidir_linear.hpp"
#include "embedding_rows.hpp"

#include <algorithm>
#include <functional>
#include <unordered_map>
#include <unordered_set>

namespace cv84x6::backend {

namespace {

using StageResolveFn = std::function<bool(const ggml_tensor*, BufferContext*&, uint8_t&)>;

bool emit_bidir_norm(MultiCoreCmdBuffer& cmd, const StageResolveFn& resolve_slot, BidirNormKind kind,
                     const ggml_tensor* w, const ggml_tensor* b, float eps, uint32_t M, uint32_t H,
                     uint8_t tag_act, uint64_t off_in, uint64_t off_out, uint16_t& msg) {
    if (kind == BidirNormKind::None) return true;
    BufferContext *wb = nullptr, *bb = nullptr;
    uint8_t tag_w = kTagLayerWeights, tag_b = kTagLayerWeights;
    if (w && !resolve_slot(w, wb, tag_w)) return false;
    if (b && !resolve_slot(b, bb, tag_b)) return false;
    if (kind == BidirNormKind::LayerNorm) {
        if (!wb) return false;
        LayerNormConfig ln;
        ln.M = M;
        ln.hidden = H;
        ln.eps = eps;
        ln.has_bias = (b != nullptr);
        ln.tag_input = tag_act;
        ln.tag_weight = tag_w;
        ln.tag_bias = tag_b;
        ln.tag_output = tag_act;
        ln.offset_input = off_in;
        ln.offset_weight = wb->offset_of(w);
        ln.offset_bias = b ? bb->offset_of(b) : 0ULL;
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
        rn.offset_weight = w ? wb->offset_of(w) : 0ULL;
        rn.offset_output = off_out;
        rn.emit_end_barrier = true;
        rn.barrier_msg_id = msg++;
        emit_rmsnorm_4core(cmd, rn);
    }
    return true;
}

} // namespace

const CachedBidirPlan* BidirRequest::lookup_plan() {
    // Plan cache key: (structural_hash, weight_layout_hash, S, num_cores, core_start)
    uint64_t plan_key = bidir_hash_mix(g.structural_hash, weight_layout_hash);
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
        const uint64_t q_bytes = align_up(static_cast<uint64_t>(S) * max_q_dim * 2ULL, 4096ULL);
        const uint64_t kv_bytes = align_up(static_cast<uint64_t>(S) * max_kv_dim * 2ULL, 4096ULL);
        const uint64_t off_qkv = alloc_act(q_bytes + 2ULL * kv_bytes);
        const uint64_t off_k = off_qkv + q_bytes;
        const uint64_t off_v = off_k + kv_bytes;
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
            const uint32_t mh = std::max<uint32_t>(1u, mask_domain_heads[d]);
            mask_offs[d] = alloc_rm(static_cast<uint64_t>(mh) * S * kv_bucket * sizeof(float));
        }
        std::vector<uint64_t> cos_offs(rope_domains.size(), 0ULL);
        std::vector<uint64_t> sin_offs(rope_domains.size(), 0ULL);
        for (size_t d = 0; d < rope_domains.size(); ++d) {
            const uint64_t cs_bytes = static_cast<uint64_t>(S) * (rope_domains[d].rotary_dim / 2u) * sizeof(float);
            cos_offs[d] = alloc_rm(cs_bytes);
            sin_offs[d] = alloc_rm(cs_bytes);
        }
        const uint64_t rm_total = std::max<uint64_t>(4096ULL, align_up(rm_off, 4096ULL));

        // Build 1 or more MultiCoreCmdBuffer stages: keeps small models 1-launch while
        // preventing 20-bit cmd_id_dep wraparound and >20 weight-buffer overflow on deep encoders.
        constexpr size_t kMaxStageCmdsPerCore = 320000u;
        std::vector<BidirStage> stages;
        MultiCoreCmdBuffer cmd(rt->topology());
        uint16_t msg = 0x18;
        cmd.emit_all_cores_barrier(msg++);
        std::unordered_map<uint32_t, uint8_t> stage_tag_map;
        std::vector<std::pair<uint32_t, uint8_t>> stage_bindings;
        bool stage_has_work = false;

        auto stage_cmds_exceeded = [&]() -> bool {
            for (uint32_t c = 0; c < cmd.num_cores(); ++c) {
                if (cmd.core(c).bdc_cmd_count() >= kMaxStageCmdsPerCore ||
                    cmd.core(c).gdma_cmd_count() >= kMaxStageCmdsPerCore) {
                    return true;
                }
            }
            return false;
        };

        auto flush_stage = [&]() {
            if (!stage_has_work) return;
            cmd.finalize();
            BidirStage st;
            st.weight_bindings = std::move(stage_bindings);
            st.cmd = rt->upload_cmd_buffer(cmd);
            stages.push_back(std::move(st));
            cmd = MultiCoreCmdBuffer(rt->topology());
            msg = 0x18;
            cmd.emit_all_cores_barrier(msg++);
            stage_tag_map.clear();
            stage_bindings.clear();
            stage_has_work = false;
        };

        auto ensure_stage_capacity = [&](const std::vector<const ggml_tensor*>& needed_tensors) -> bool {
            std::unordered_set<uint32_t> needed_idxs;
            for (const ggml_tensor* t : needed_tensors) {
                if (!t) continue;
                BufferContext* b = nullptr;
                uint32_t idx = 0;
                if (!resolve_weight_buffer(t, b, idx)) return false;
                needed_idxs.insert(idx);
            }
            size_t extra = 0;
            for (uint32_t idx : needed_idxs) {
                if (stage_tag_map.find(idx) == stage_tag_map.end()) ++extra;
            }
            if (stage_has_work &&
                (stage_tag_map.size() + extra > kWeightTags.size() || stage_cmds_exceeded())) {
                flush_stage();
            }
            return needed_idxs.size() <= kWeightTags.size();
        };

        StageResolveFn resolve_stage_slot = [&](const ggml_tensor* t, BufferContext*& out_buf, uint8_t& out_tag) -> bool {
            uint32_t idx = 0;
            if (!resolve_weight_buffer(t, out_buf, idx)) return false;
            auto it = stage_tag_map.find(idx);
            if (it != stage_tag_map.end()) {
                out_tag = it->second;
                return true;
            }
            if (stage_bindings.size() >= kWeightTags.size()) return false;
            out_tag = kWeightTags[stage_bindings.size()];
            stage_tag_map.emplace(idx, out_tag);
            stage_bindings.emplace_back(idx, out_tag);
            return true;
        };

        auto emit_lin = [&](const ggml_tensor* w, const ggml_tensor* b, uint64_t off_in, uint64_t off_out,
                            bool emit_end_barrier) -> bool {
            BufferContext *wb = nullptr, *bb = nullptr;
            uint8_t tw = kTagLayerWeights, tb = kTagLayerWeights;
            if (!resolve_stage_slot(w, wb, tw)) return false;
            if (b && !resolve_stage_slot(b, bb, tb)) return false;
            return emit_bidir_linear(cmd, wb, tw, bb, tb, *rt, w, b, S,
                                     kTagActNeuron, off_in, kTagActNeuron, off_out, msg, emit_end_barrier);
        };

        // Optional input tok_norm on NPU
        if (g.has_fused_prologue && g.tok_norm_kind != BidirNormKind::None) {
            if (!ensure_stage_capacity({g.tok_norm_w, g.tok_norm_b})) return nullptr;
            if (!emit_bidir_norm(cmd, resolve_stage_slot, g.tok_norm_kind, g.tok_norm_w, g.tok_norm_b,
                                 g.tok_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden, msg)) {
                return nullptr;
            }
            stage_has_work = true;
        }

        for (size_t li = 0; li < g.layers.size(); ++li) {
            const auto& l = g.layers[li];

            const std::vector<const ggml_tensor*> layer_weights = {
                l.attn_pre_norm_w, l.attn_pre_norm_b, l.attn_post_norm_w, l.attn_post_norm_b,
                l.wqkv, l.wqkv_b, l.wq, l.wq_b, l.wk, l.wk_b, l.wv, l.wv_b,
                l.q_norm_w, l.k_norm_w, l.q_norm_b, l.k_norm_b, l.wo, l.wo_b,
                l.ffn_pre_norm_w, l.ffn_pre_norm_b, l.ffn_post_norm_w, l.ffn_post_norm_b,
                l.ffn_gate_w, l.ffn_gate_b, l.ffn_up_w, l.ffn_up_b, l.ffn_down_w, l.ffn_down_b
            };
            if (!ensure_stage_capacity(layer_weights)) return nullptr;

            // 1. Attention input (Pre-Norm or direct hidden for Post-Norm / layer 0 identity)
            uint64_t attn_in = off_hidden;
            if (!l.is_post_norm && l.attn_pre_norm_kind != BidirNormKind::None) {
                if (!emit_bidir_norm(cmd, resolve_stage_slot, l.attn_pre_norm_kind, l.attn_pre_norm_w, l.attn_pre_norm_b,
                                     l.attn_pre_norm_eps, S, H, kTagActNeuron, off_hidden, off_norm, msg)) {
                    return nullptr;
                }
                attn_in = off_norm;
            }

            // 2. QKV projections
            const bool is_fused_qkv = (l.wqkv != nullptr);
            if (is_fused_qkv) {
                if (!emit_lin(l.wqkv, l.wqkv_b, attn_in, off_qkv, true)) return nullptr;
            } else {
                if (!emit_lin(l.wq, l.wq_b, attn_in, off_qkv, false) ||
                    !emit_lin(l.wk, l.wk_b, attn_in, off_k, false) ||
                    !emit_lin(l.wv, l.wv_b, attn_in, off_v, true)) {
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
                ba.rope_interleaved = l.has_rope &&
                                      ((l.rope.mode & (GGML_ROPE_TYPE_NEOX | GGML_ROPE_TYPE_MROPE | GGML_ROPE_TYPE_VISION)) == 0);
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
                    BufferContext* qnb = nullptr;
                    uint8_t qnt = kTagLayerWeights;
                    if (!resolve_stage_slot(l.q_norm_w, qnb, qnt)) return nullptr;
                    ba.tag_qk_norm_w = qnt;
                    ba.offset_q_norm_w = qnb->offset_of(l.q_norm_w);
                    ba.offset_k_norm_w = qnb->offset_of(l.k_norm_w);
                    if (l.q_norm_b) ba.offset_q_norm_b = qnb->offset_of(l.q_norm_b);
                    if (l.k_norm_b) ba.offset_k_norm_b = qnb->offset_of(l.k_norm_b);
                }
                ba.tag_rope_mask = kTagRopeMask;
                const uint32_t mdom = layer_mask_dom[li];
                ba.offset_attn_mask = mask_offs[mdom];
                ba.attn_mask_head_stride =
                    (mask_domain_heads[mdom] > 1u) ? (static_cast<uint64_t>(S) * kv_bucket * sizeof(float)) : 0ULL;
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
            if (!emit_lin(l.wo, l.wo_b, off_attn_out, off_proj_tmp, true)) return nullptr;

            // 5. Optional Sandwich attn_post_norm BEFORE residual add
            if (!l.is_post_norm && l.attn_post_norm_before_res && l.attn_post_norm_kind != BidirNormKind::None) {
                if (!emit_bidir_norm(cmd, resolve_stage_slot, l.attn_post_norm_kind, l.attn_post_norm_w, l.attn_post_norm_b,
                                     l.attn_post_norm_eps, S, H, kTagActNeuron, off_proj_tmp, off_proj_tmp, msg)) {
                    return nullptr;
                }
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
                if (!emit_bidir_norm(cmd, resolve_stage_slot, l.attn_post_norm_kind, l.attn_post_norm_w, l.attn_post_norm_b,
                                     l.attn_post_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden, msg)) {
                    return nullptr;
                }
                ffn_in = off_hidden;
            } else if (!l.is_post_norm && l.ffn_pre_norm_kind != BidirNormKind::None) {
                if (!emit_bidir_norm(cmd, resolve_stage_slot, l.ffn_pre_norm_kind, l.ffn_pre_norm_w, l.ffn_pre_norm_b,
                                     l.ffn_pre_norm_eps, S, H, kTagActNeuron, off_hidden, off_norm, msg)) {
                    return nullptr;
                }
                ffn_in = off_norm;
            }

            // 7. FFN (Plain MLP / Separate GLU / Split-GLU) -> off_proj_tmp
            if (l.ffn_kind == BidirFfnKind::PlainMlp) {
                if (!emit_lin(l.ffn_up_w, l.ffn_up_b, ffn_in, off_ffn0, true)) return nullptr;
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
                if (!emit_lin(l.ffn_up_w, l.ffn_up_b, ffn_in, off_ffn0, true)) return nullptr;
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
                // Separate GLU: fuse in-LMEM SwiGLU/GeGLU when gate & up share a buffer with no bias
                RepackedTensorInfo gm{}, um{};
                BufferContext *gb = nullptr, *ub = nullptr, *gslot = nullptr;
                uint8_t gtag = kTagLayerWeights;
                if (!l.ffn_gate_b && !l.ffn_up_b &&
                    resolve_weight_meta(l.ffn_gate_w, gb, gm) &&
                    resolve_weight_meta(l.ffn_up_w, ub, um) && gb == ub &&
                    resolve_stage_slot(l.ffn_gate_w, gslot, gtag) && gslot == gb &&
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
                    fg.tag_weight = gtag;
                    fg.tag_scale_zp = gtag;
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
                    if (!emit_lin(l.ffn_gate_w, l.ffn_gate_b, ffn_in, off_ffn0, false) ||
                        !emit_lin(l.ffn_up_w, l.ffn_up_b, ffn_in, off_ffn1, true)) {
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
            if (!emit_lin(l.ffn_down_w, l.ffn_down_b, off_ffn_act, off_proj_tmp, true)) return nullptr;

            // Optional Sandwich ffn_post_norm BEFORE residual add
            if (!l.is_post_norm && l.ffn_post_norm_before_res && l.ffn_post_norm_kind != BidirNormKind::None) {
                if (!emit_bidir_norm(cmd, resolve_stage_slot, l.ffn_post_norm_kind, l.ffn_post_norm_w, l.ffn_post_norm_b,
                                     l.ffn_post_norm_eps, S, H, kTagActNeuron, off_proj_tmp, off_proj_tmp, msg)) {
                    return nullptr;
                }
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
                if (!emit_bidir_norm(cmd, resolve_stage_slot, l.ffn_post_norm_kind, l.ffn_post_norm_w, l.ffn_post_norm_b,
                                     l.ffn_post_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden, msg)) {
                    return nullptr;
                }
            }
            stage_has_work = true;
        }

        // Optional final output_norm (Pre-Norm encoders)
        if (g.output_norm_kind != BidirNormKind::None) {
            if (!ensure_stage_capacity({g.output_norm_w, g.output_norm_b})) return nullptr;
            if (!emit_bidir_norm(cmd, resolve_stage_slot, g.output_norm_kind, g.output_norm_w, g.output_norm_b,
                                 g.output_norm_eps, S, H, kTagActNeuron, off_hidden, off_hidden, msg)) {
                return nullptr;
            }
            stage_has_work = true;
        }

        flush_stage();
        if (stages.empty()) return nullptr;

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
        plan.stages = std::move(stages);

        it_p = pcache.emplace(plan_key, std::move(plan)).first;
        ctx.bidir_lru.push_back(plan_key);
    }
    return &it_p->second;
}

} // namespace cv84x6::backend
